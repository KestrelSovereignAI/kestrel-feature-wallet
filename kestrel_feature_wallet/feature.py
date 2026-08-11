"""
Multi-Currency Wallet Agent (Async)

A Feature Agent that manages the Kestrel agent's economic identity and transactions.
Supports multiple currencies (FIL, USDC, USDT) for Lighthouse storage payments.

Cryostasis Integration:
- Monitors balance against cryostasis threshold
- Can trigger dormancy when funds are low
- Supports wake-up funding
"""

import asyncio
from decimal import Decimal, InvalidOperation, getcontext
from typing import List, Dict, Optional
from datetime import datetime, timezone
from enum import Enum
import logging
import uuid
import aiosqlite

# Set precision for Decimal calculations
getcontext().prec = 18

logger = logging.getLogger(__name__)


class Currency(Enum):
    """Supported currencies for wallet operations."""
    FIL = "FIL"      # Filecoin (primary)
    USDC = "USDC"    # USD Coin (stablecoin)
    USDT = "USDT"    # Tether (stablecoin)
    USD = "USD"      # Internal USD tracking


# Default exchange rates (FIL varies, stablecoins ~$1)
# In production, these would come from an oracle/API
DEFAULT_EXCHANGE_RATES = {
    Currency.FIL: Decimal("5.50"),   # 1 FIL = $5.50
    Currency.USDC: Decimal("1.00"),  # 1 USDC = $1
    Currency.USDT: Decimal("1.00"),  # 1 USDT = $1
    Currency.USD: Decimal("1.00"),   # 1 USD = $1 (reference)
}


class WalletAgent:
    """
    A Feature Agent that manages the Kestrel agent's economic identity and transactions.

    Supports:
    - Multiple currencies (FIL, USDC, USDT)
    - Main and audit balances
    - Cryostasis threshold monitoring
    - Async SQLite persistence via aiosqlite

    Architecture:
    - 90% of deposits go to main balance (operations)
    - 10% of deposits go to audit reserve (governance)
    """

    def __init__(
        self,
        agent_id: str = "default",
        initial_balance: Decimal = Decimal('100.0'),
        initial_currency: Currency = Currency.FIL,
        db_path: Optional[str] = None,
        cryostasis_threshold_usd: Optional[Decimal] = None,
    ):
        """
        Initialize the wallet agent.

        Args:
            agent_id: Unique agent identifier
            initial_balance: Starting balance
            initial_currency: Currency for initial balance (default FIL)
            db_path: Path to SQLite database for async persistence
            cryostasis_threshold_usd: Minimum USD balance before cryostasis
        """
        self.agent_id = agent_id
        self.db_path = db_path
        self._initial_balance = initial_balance
        self._initial_currency = initial_currency
        self.transaction_history: List[Dict] = []
        self._initialized = False
        # A persistent wallet's Python mapping is a local *snapshot*, not a
        # cross-process authority.  SQLite remains the authority and callers
        # making an async decision must explicitly refresh it first.  Synchronous
        # compatibility APIs intentionally expose only this stamped snapshot: we
        # must never block an event loop with a synchronous SQLite read merely to
        # make a legacy getter appear current.
        self._balance_snapshot_at: datetime | None = None
        # Serializes local callers while SQLite's BEGIN IMMEDIATE transaction
        # provides the cross-process atomicity for durable debit intents.
        self._debit_intent_lock = asyncio.Lock()
        # Every durable balance mutation, not just delegated debit intents,
        # shares this local gate and SQLite's BEGIN IMMEDIATE writer boundary.
        # Separate WalletAgent instances still rely on SQLite for correctness.
        self._balance_mutation_lock = asyncio.Lock()

        # Multi-currency balances
        self._balances: Dict[Currency, Dict[str, Decimal]] = {
            currency: {"main": Decimal("0"), "audit": Decimal("0")}
            for currency in Currency
        }

        # Exchange rates (updateable)
        self._exchange_rates = DEFAULT_EXCHANGE_RATES.copy()

        # Cryostasis threshold
        self._cryostasis_threshold_usd = cryostasis_threshold_usd or Decimal("0.02")

    async def initialize(self) -> None:
        """Async initialization - load from database or set defaults."""
        if self._initialized:
            return

        # Initialize Filecoin-related attributes
        self._filecoin_address: Optional[str] = None
        self._filecoin_adapter = None
        self._last_sync: Optional[datetime] = None

        # A first persistent boot must seed state under the same immediate
        # transaction used by every later balance mutation.  Otherwise two
        # WalletAgent instances can both observe an empty database and overwrite
        # each other's initial/intent state with stale in-memory snapshots.
        if self.db_path:
            await self._load_or_seed_persistent_state()
            logger.info(f"WalletAgent loaded from database for agent {self.agent_id}")
            # Also try to load Filecoin address
            await self._load_filecoin_address_from_db()
        else:
            # Initialize with defaults (90% main, 10% audit)
            main_amount = self._initial_balance * Decimal('0.9')
            audit_amount = self._initial_balance * Decimal('0.1')

            self._balances[self._initial_currency]["main"] = main_amount
            self._balances[self._initial_currency]["audit"] = audit_amount

            logger.info(
                f"WalletAgent initialized: {main_amount} {self._initial_currency.value} main, "
                f"{audit_amount} {self._initial_currency.value} audit"
            )

        self._balance_snapshot_at = datetime.now(timezone.utc)
        self._initialized = True

    # =========================================================================
    # Multi-Currency Balance Methods
    # =========================================================================

    def get_balance(self, currency: Currency = Currency.FIL, balance_type: str = "main") -> Decimal:
        """
        Get balance for a specific currency and type.

        Args:
            currency: Currency to check
            balance_type: "main" or "audit"

        Returns:
            Balance in specified currency
        """
        return self._balances[currency].get(balance_type, Decimal("0"))

    def get_total_balance(self, currency: Currency = Currency.FIL) -> Decimal:
        """Get total balance (main + audit) for a currency."""
        return self._balances[currency]["main"] + self._balances[currency]["audit"]

    def get_total_balance_usd(self) -> Decimal:
        """Get total balance across all currencies in USD."""
        total = Decimal("0")
        for currency in Currency:
            if currency == Currency.USD:
                continue
            currency_total = self.get_total_balance(currency)
            rate = self._exchange_rates.get(currency, Decimal("1"))
            total += currency_total * rate
        return total

    def get_audit_balance(self, currency: Currency = Currency.FIL) -> Decimal:
        """Get audit balance for a currency."""
        return self._balances[currency]["audit"]

    def get_all_balances(self) -> Dict[str, Dict[str, str]]:
        """
        Get all balances across all currencies.

        Returns:
            Dict mapping currency name to {main, audit} balances
        """
        return {
            currency.value: {
                "main": str(balances["main"]),
                "audit": str(balances["audit"]),
                "total": str(balances["main"] + balances["audit"]),
            }
            for currency, balances in self._balances.items()
        }

    @property
    def balance_snapshot_at(self) -> datetime | None:
        """UTC time of the local balance snapshot, or ``None`` before refresh.

        This is deliberately metadata, not a freshness promise: another process
        may commit a SQLite mutation immediately after this snapshot.  Async
        decision paths use :meth:`refresh_balance_snapshot` before evaluating
        cached balances; synchronous callers can only inspect this snapshot.
        """

        return self._balance_snapshot_at

    async def refresh_balance_snapshot(self) -> None:
        """Refresh this wallet's local cache from the durable authority.

        The method is the explicit async boundary for cross-process freshness.
        It does not use a synchronous database call (which would deadlock or
        block a running event loop).  In-memory wallets are already their own
        authority, so the operation simply stamps the current mapping.
        """

        if self.db_path:
            await self._load_or_seed_persistent_state()
        self._balance_snapshot_at = datetime.now(timezone.utc)

    async def get_balance_fresh(
        self, currency: Currency = Currency.FIL, balance_type: str = "main"
    ) -> Decimal:
        """Return a balance after an authoritative async snapshot refresh."""

        await self.refresh_balance_snapshot()
        return self.get_balance(currency, balance_type)

    async def can_afford_fresh(
        self,
        amount: Decimal,
        currency: Currency = Currency.FIL,
        balance_type: str = "main",
    ) -> bool:
        """Evaluate affordability against a freshly read durable snapshot."""

        await self.refresh_balance_snapshot()
        return self.can_afford(amount, currency, balance_type)

    async def get_total_balance_usd_fresh(self) -> Decimal:
        """Return total USD value after an authoritative async refresh."""

        await self.refresh_balance_snapshot()
        return self.get_total_balance_usd()

    async def check_cryostasis_threshold_fresh(self) -> bool:
        """Evaluate cryostasis from a fresh durable balance snapshot."""

        await self.refresh_balance_snapshot()
        return self.check_cryostasis_threshold()

    async def get_status_fresh(self) -> Dict:
        """Report wallet status from a freshly read durable snapshot."""

        await self.refresh_balance_snapshot()
        return self.get_status()

    # =========================================================================
    # Exchange Rate Management
    # =========================================================================

    def update_exchange_rate(self, currency: Currency, rate_usd: Decimal) -> None:
        """
        Update exchange rate for a currency.

        Args:
            currency: Currency to update
            rate_usd: New rate in USD per unit
        """
        self._exchange_rates[currency] = rate_usd
        logger.info(f"Exchange rate updated: 1 {currency.value} = ${rate_usd}")

    def convert_to_usd(self, amount: Decimal, currency: Currency) -> Decimal:
        """Convert amount from currency to USD."""
        rate = self._exchange_rates.get(currency, Decimal("1"))
        return amount * rate

    def convert_from_usd(self, amount_usd: Decimal, target_currency: Currency) -> Decimal:
        """Convert USD amount to target currency."""
        rate = self._exchange_rates.get(target_currency, Decimal("1"))
        if rate == 0:
            return Decimal("0")
        return amount_usd / rate

    # =========================================================================
    # Transaction Methods
    # =========================================================================

    @staticmethod
    def _empty_balances() -> Dict[Currency, Dict[str, Decimal]]:
        return {
            currency: {"main": Decimal("0"), "audit": Decimal("0")}
            for currency in Currency
        }

    async def _balances_for_update(
        self, db: aiosqlite.Connection, *, seed_if_missing: bool
    ) -> Dict[Currency, Dict[str, Decimal]]:
        """Read the authoritative balance state while holding SQLite's writer.

        Legacy ``wallet_state`` rows are upgraded inside this same transaction;
        no caller can observe/mutate a half-migrated wallet.  The returned
        mapping is deliberately detached from ``self._balances`` because that
        cache may be stale in another process.
        """

        await self._ensure_debit_intent_schema(db)
        balances = self._empty_balances()
        cursor = await db.execute(
            """SELECT currency, balance_type, balance FROM wallet_balances
               WHERE agent_id = ?""",
            (self.agent_id,),
        )
        rows = await cursor.fetchall()
        if rows:
            present: set[tuple[str, str]] = set()
            for currency_raw, balance_type, balance in rows:
                try:
                    currency = Currency(currency_raw)
                except ValueError:
                    continue
                if balance_type in {"main", "audit"}:
                    balances[currency][balance_type] = Decimal(balance)
                    present.add((currency.value, balance_type))
            # A mixed-schema upgrade can already have *some* modern rows while
            # FIL remains exclusively in the legacy wallet_state row.  Merge
            # those legacy FIL splits before materializing sparse zero rows;
            # otherwise the first non-FIL modern balance silently discards
            # real FIL main/audit funds.
            missing_fil_splits = {
                balance_type
                for balance_type in ("main", "audit")
                if (Currency.FIL.value, balance_type) not in present
            }
            if missing_fil_splits:
                cursor = await db.execute(
                    "SELECT main_balance, audit_balance FROM wallet_state WHERE agent_id = ?",
                    (self.agent_id,),
                )
                legacy = await cursor.fetchone()
                if legacy is not None:
                    if "main" in missing_fil_splits:
                        balances[Currency.FIL]["main"] = Decimal(legacy[0])
                    if "audit" in missing_fil_splits:
                        balances[Currency.FIL]["audit"] = Decimal(legacy[1])
            # Older multi-currency rows can be sparse. Materialize missing
            # zero splits while the writer is held so a later UPDATE never
            # silently affects zero rows.
            for currency, split in balances.items():
                for balance_type, amount in split.items():
                    if (currency.value, balance_type) not in present:
                        await db.execute(
                            """INSERT INTO wallet_balances
                                   (agent_id, currency, balance_type, balance, updated_at)
                               VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                               ON CONFLICT(agent_id, currency, balance_type) DO NOTHING""",
                            (
                                self.agent_id,
                                currency.value,
                                balance_type,
                                str(amount),
                            ),
                        )
            return balances

        cursor = await db.execute(
            "SELECT main_balance, audit_balance FROM wallet_state WHERE agent_id = ?",
            (self.agent_id,),
        )
        legacy = await cursor.fetchone()
        if legacy is not None:
            balances[Currency.FIL]["main"] = Decimal(legacy[0])
            balances[Currency.FIL]["audit"] = Decimal(legacy[1])
        elif not seed_if_missing:
            return balances
        else:
            balances[self._initial_currency]["main"] = (
                self._initial_balance * Decimal("0.9")
            )
            balances[self._initial_currency]["audit"] = (
                self._initial_balance * Decimal("0.1")
            )

        for currency, split in balances.items():
            for balance_type, amount in split.items():
                await db.execute(
                    """INSERT INTO wallet_balances
                           (agent_id, currency, balance_type, balance, updated_at)
                       VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                       ON CONFLICT(agent_id, currency, balance_type) DO NOTHING""",
                    (self.agent_id, currency.value, balance_type, str(amount)),
                )
        await db.execute(
            """INSERT INTO wallet_state
                   (agent_id, main_balance, audit_balance, updated_at)
               VALUES (?, ?, ?, CURRENT_TIMESTAMP)
               ON CONFLICT(agent_id) DO UPDATE SET
                   main_balance = excluded.main_balance,
                   audit_balance = excluded.audit_balance,
                   updated_at = CURRENT_TIMESTAMP""",
            (
                self.agent_id,
                str(balances[Currency.FIL]["main"]),
                str(balances[Currency.FIL]["audit"]),
            ),
        )
        return balances

    async def _load_or_seed_persistent_state(self) -> None:
        """Synchronize this cache from the single durable wallet authority."""

        assert self.db_path is not None
        async with self._balance_mutation_lock:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("BEGIN IMMEDIATE")
                try:
                    balances = await self._balances_for_update(db, seed_if_missing=True)
                    cursor = await db.execute(
                        """SELECT transaction_type, currency, amount, memo, new_balance, created_at
                           FROM wallet_transactions WHERE agent_id = ?
                           ORDER BY id DESC LIMIT 100""",
                        (self.agent_id,),
                    )
                    rows = await cursor.fetchall()
                    await db.commit()
                except BaseException:
                    await db.rollback()
                    raise
        self._balances = balances
        self._balance_snapshot_at = datetime.now(timezone.utc)
        self.transaction_history = [
            {
                "type": row[0],
                "currency": row[1],
                "amount": row[2],
                "memo": row[3],
                "new_balance": row[4],
                "timestamp": row[5],
            }
            for row in reversed(rows)
        ]

    async def _mutate_balance(
        self,
        *,
        currency: Currency,
        balance_type: str,
        delta: Decimal,
        transaction_type: str,
        memo: str,
        require_sufficient: bool,
    ) -> tuple[bool, Decimal]:
        """Atomically read-modify-write one balance and its audit record.

        This is the one persistent mutation path for transfer, deposit, audit
        fees, and external balance reconciliation.  It never writes an entire
        stale in-memory cache back to SQLite, which is what previously let a
        legacy write erase a committed durable-intent debit from another
        WalletAgent process.
        """

        if balance_type not in {"main", "audit"}:
            raise ValueError("wallet balance type is invalid")
        if not isinstance(delta, Decimal) or not delta.is_finite() or delta == 0:
            raise ValueError("wallet balance mutation must be a finite non-zero Decimal")

        if not self.db_path:
            current = self._balances[currency][balance_type]
            if require_sufficient and current + delta < 0:
                return False, current
            new_balance = current + delta
            self._balances[currency][balance_type] = new_balance
            self._balance_snapshot_at = datetime.now(timezone.utc)
            self.transaction_history.append(
                {
                    "type": transaction_type,
                    "currency": currency.value,
                    "amount": str(abs(delta)),
                    "memo": memo,
                    "new_balance": str(new_balance),
                    "timestamp": self._get_timestamp(),
                }
            )
            return True, new_balance

        async with self._balance_mutation_lock:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("BEGIN IMMEDIATE")
                try:
                    balances = await self._balances_for_update(db, seed_if_missing=True)
                    current = balances[currency][balance_type]
                    if (
                        delta < 0
                        and await self._delegated_child_spending_is_fenced(db)
                    ):
                        await db.commit()
                        self._balances = balances
                        return False, current
                    if require_sufficient and current + delta < 0:
                        await db.commit()
                        self._balances = balances
                        return False, current
                    new_balance = current + delta
                    balances[currency][balance_type] = new_balance
                    await db.execute(
                        """UPDATE wallet_balances SET balance = ?, updated_at = CURRENT_TIMESTAMP
                           WHERE agent_id = ? AND currency = ? AND balance_type = ?""",
                        (str(new_balance), self.agent_id, currency.value, balance_type),
                    )
                    if currency is Currency.FIL:
                        await db.execute(
                            """INSERT INTO wallet_state
                                   (agent_id, main_balance, audit_balance, updated_at)
                               VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                               ON CONFLICT(agent_id) DO UPDATE SET
                                   main_balance = excluded.main_balance,
                                   audit_balance = excluded.audit_balance,
                                   updated_at = CURRENT_TIMESTAMP""",
                            (
                                self.agent_id,
                                str(balances[Currency.FIL]["main"]),
                                str(balances[Currency.FIL]["audit"]),
                            ),
                        )
                    await db.execute(
                        """INSERT INTO wallet_transactions
                               (agent_id, transaction_type, currency, amount, memo, new_balance)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            self.agent_id,
                            transaction_type,
                            currency.value,
                            str(abs(delta)),
                            memo,
                            str(new_balance),
                        ),
                    )
                    await db.commit()
                except BaseException:
                    await db.rollback()
                    raise
        self._balances = balances
        self._balance_snapshot_at = datetime.now(timezone.utc)
        self.transaction_history.append(
            {
                "type": transaction_type,
                "currency": currency.value,
                "amount": str(abs(delta)),
                "memo": memo,
                "new_balance": str(new_balance),
                "timestamp": self._get_timestamp(),
            }
        )
        return True, new_balance

    async def _set_currency_total_from_external_source(
        self,
        *,
        currency: Currency,
        total: Decimal,
        transaction_type: str,
        memo: str,
    ) -> tuple[Decimal, Decimal]:
        """Reconcile a currency total without writing a stale whole snapshot."""

        if not isinstance(total, Decimal) or not total.is_finite() or total < 0:
            raise ValueError("external wallet balance must be a finite non-negative Decimal")
        if not self.db_path:
            old_total = self.get_total_balance(currency)
            self._balances[currency]["main"] += total - old_total
            self._balance_snapshot_at = datetime.now(timezone.utc)
            return old_total, total

        async with self._balance_mutation_lock:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("BEGIN IMMEDIATE")
                try:
                    balances = await self._balances_for_update(db, seed_if_missing=True)
                    old_total = balances[currency]["main"] + balances[currency]["audit"]
                    new_main = balances[currency]["main"] + (total - old_total)
                    balances[currency]["main"] = new_main
                    await db.execute(
                        """UPDATE wallet_balances SET balance = ?, updated_at = CURRENT_TIMESTAMP
                           WHERE agent_id = ? AND currency = ? AND balance_type = 'main'""",
                        (str(new_main), self.agent_id, currency.value),
                    )
                    if currency is Currency.FIL:
                        await db.execute(
                            """INSERT INTO wallet_state
                                   (agent_id, main_balance, audit_balance, updated_at)
                               VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                               ON CONFLICT(agent_id) DO UPDATE SET
                                   main_balance = excluded.main_balance,
                                   audit_balance = excluded.audit_balance,
                                   updated_at = CURRENT_TIMESTAMP""",
                            (
                                self.agent_id,
                                str(balances[Currency.FIL]["main"]),
                                str(balances[Currency.FIL]["audit"]),
                            ),
                        )
                    if old_total != total:
                        await db.execute(
                            """INSERT INTO wallet_transactions
                                   (agent_id, transaction_type, currency, amount, memo, new_balance)
                               VALUES (?, ?, ?, ?, ?, ?)""",
                            (
                                self.agent_id,
                                transaction_type,
                                currency.value,
                                str(abs(total - old_total)),
                                memo,
                                str(new_main),
                            ),
                        )
                    await db.commit()
                except BaseException:
                    await db.rollback()
                    raise
        self._balances = balances
        self._balance_snapshot_at = datetime.now(timezone.utc)
        if old_total != total:
            self.transaction_history.append(
                {
                    "type": transaction_type,
                    "currency": currency.value,
                    "amount": str(abs(total - old_total)),
                    "memo": memo,
                    "new_balance": str(new_main),
                    "timestamp": self._get_timestamp(),
                }
            )
        return old_total, total

    def can_afford(
        self,
        amount: Decimal,
        currency: Currency = Currency.FIL,
        balance_type: str = "main",
    ) -> bool:
        """Check the local balance snapshot only.

        Persistent wallets may have been changed by another process after the
        latest snapshot.  This compatibility method must not authorize an
        irreversible action; async callers use :meth:`can_afford_fresh` and
        still rely on the atomic mutation path for final enforcement.
        """
        return self._balances[currency][balance_type] >= amount

    def can_afford_usd(self, amount_usd: Decimal) -> bool:
        """Check local snapshot USD value; use the fresh async method for decisions."""
        return self.get_total_balance_usd() >= amount_usd

    def can_afford_audit(self, amount: Decimal, currency: Currency = Currency.FIL) -> bool:
        """Check the local snapshot audit balance only."""
        return self._balances[currency]["audit"] >= amount

    async def transfer(
        self,
        amount: Decimal,
        memo: str,
        currency: Currency = Currency.FIL,
    ) -> bool:
        """
        Transfer from main balance.

        Args:
            amount: Amount to transfer
            memo: Transaction memo
            currency: Currency to use

        Returns:
            True if successful
        """
        if amount <= 0:
            return False
        success, new_balance = await self._mutate_balance(
            currency=currency,
            balance_type="main",
            delta=-amount,
            transaction_type=f"transfer_{currency.value}",
            memo=memo,
            require_sufficient=True,
        )
        if not success:
            logger.warning(
                f"Transaction failed: Insufficient {currency.value} for {memo}. "
                f"Need {amount}, have {new_balance}."
            )
            return False

        logger.info(
            f"Transaction successful: {memo} for {amount} {currency.value}. "
            f"New balance: {new_balance} {currency.value}"
        )
        return True

    async def deduct_audit_fee(
        self,
        amount: Decimal,
        memo: str,
        currency: Currency = Currency.FIL,
    ) -> bool:
        """Deduct from audit balance."""
        if amount <= 0:
            return False
        success, new_balance = await self._mutate_balance(
            currency=currency,
            balance_type="audit",
            delta=-amount,
            transaction_type=f"audit_{currency.value}",
            memo=memo,
            require_sufficient=True,
        )
        if not success:
            logger.warning(
                f"Audit fee failed: Insufficient {currency.value} for {memo}. "
                f"Need {amount}, have {new_balance}."
            )
            return False

        logger.info(
            f"Audit fee deducted: {memo} for {amount} {currency.value}. "
            f"New audit balance: {new_balance} {currency.value}"
        )
        return True

    async def deposit(
        self,
        amount: Decimal,
        currency: Currency = Currency.FIL,
        to_audit: bool = False,
        memo: str = "deposit",
    ) -> bool:
        """
        Deposit funds into the wallet.

        Args:
            amount: Amount to deposit
            currency: Currency being deposited
            to_audit: If True, deposit to audit balance
            memo: Transaction memo

        Returns:
            True if successful
        """
        if amount <= 0:
            logger.warning(f"Deposit failed: Amount must be positive, got {amount}")
            return False

        balance_type = "audit" if to_audit else "main"
        success, new_balance = await self._mutate_balance(
            currency=currency,
            balance_type=balance_type,
            delta=amount,
            transaction_type=f"deposit_{balance_type}_{currency.value}",
            memo=memo,
            require_sufficient=False,
        )
        if not success:
            return False

        logger.info(
            f"Deposit successful: {amount} {currency.value} to {balance_type}. "
            f"New balance: {new_balance} {currency.value}"
        )
        return True

    async def pay_for_storage(
        self,
        amount_usd: Decimal,
        preferred_currency: Currency = Currency.FIL,
        memo: str = "storage payment",
    ) -> Optional[Dict]:
        """
        Pay for storage, preferring specified currency but falling back.

        Args:
            amount_usd: Amount in USD to pay
            preferred_currency: Preferred payment currency
            memo: Transaction memo

        Returns:
            Transaction details or None if insufficient funds
        """
        # Cross-process writers can change the local cache between tool calls.
        # Refresh before choosing a currency; each transfer remains atomic and
        # is the final sufficient-funds authority.
        await self.refresh_balance_snapshot()

        # Try preferred currency first
        amount_in_currency = self.convert_from_usd(amount_usd, preferred_currency)

        if self.can_afford(amount_in_currency, preferred_currency):
            if await self.transfer(amount_in_currency, memo, preferred_currency):
                return {
                    "success": True,
                    "currency": preferred_currency.value,
                    "amount": str(amount_in_currency),
                    "amount_usd": str(amount_usd),
                }

        # Try other currencies
        for currency in [Currency.USDC, Currency.USDT, Currency.FIL]:
            if currency == preferred_currency:
                continue

            amount_in_currency = self.convert_from_usd(amount_usd, currency)
            if self.can_afford(amount_in_currency, currency):
                if await self.transfer(amount_in_currency, memo, currency):
                    return {
                        "success": True,
                        "currency": currency.value,
                        "amount": str(amount_in_currency),
                        "amount_usd": str(amount_usd),
                    }

        logger.warning(f"Insufficient funds for storage payment: ${amount_usd}")
        return None

    # =========================================================================
    # Durable delegated-spend debit intents
    # =========================================================================

    @staticmethod
    def _debit_intent_currency(currency: object) -> Currency:
        """Normalize Core's enum-compatible delegated-wallet currency input."""

        raw = currency.value if isinstance(currency, Currency) else getattr(currency, "value", currency)
        try:
            return Currency(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError("durable debit intent has an unsupported currency") from exc

    @staticmethod
    def _debit_intent_amount(amount: Decimal) -> Decimal:
        if isinstance(amount, bool):
            raise ValueError("durable debit intent amount must be a Decimal")
        try:
            normalized = Decimal(amount)
        except (TypeError, ValueError, InvalidOperation) as exc:
            raise ValueError("durable debit intent amount is invalid") from exc
        if not normalized.is_finite() or normalized <= 0:
            raise ValueError("durable debit intent amount must be positive")
        return normalized

    async def _ensure_debit_intent_schema(self, db: aiosqlite.Connection) -> None:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS wallet_debit_intents (
                intent_id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                amount TEXT NOT NULL,
                memo TEXT NOT NULL,
                currency TEXT NOT NULL,
                state TEXT NOT NULL
                    CHECK (state IN ('prepared', 'executing', 'applied', 'rejected')),
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (agent_id, idempotency_key)
            )
            """
        )
        # Some production wallets predate the multi-currency table and load
        # exclusively from ``wallet_state``.  The intent execution transaction
        # must be able to migrate such a wallet before it mutates a balance;
        # otherwise a durable retry could either fail after prepare or debit a
        # synthetic zero balance.
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS wallet_balances (
                agent_id TEXT,
                currency TEXT,
                balance_type TEXT,
                balance TEXT,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (agent_id, currency, balance_type)
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS wallet_state (
                agent_id TEXT PRIMARY KEY,
                main_balance TEXT,
                audit_balance TEXT,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS wallet_transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id TEXT,
                transaction_type TEXT,
                currency TEXT DEFAULT 'FIL',
                amount TEXT,
                memo TEXT,
                new_balance TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # Parent-side delegated budgets used to be a transfer followed by an
        # in-memory refund flag.  A process loss between either side effect and
        # its caller acknowledgement left an operator unable to distinguish a
        # stranded hold from a duplicate credit.  Keep the hold/release key and
        # its terminal refund amount in the same SQLite authority as balances.
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS wallet_delegated_allocations (
                allocation_id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                child_did TEXT NOT NULL,
                amount TEXT NOT NULL,
                memo TEXT NOT NULL,
                currency TEXT NOT NULL,
                state TEXT NOT NULL CHECK (state IN ('held', 'released')),
                released_amount TEXT,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # The parent hold and a durable child wallet's initial allocation must
        # commit together.  This ledger makes child construction idempotent and
        # prevents a retry from either topping up an existing child or losing a
        # successful parent hold between processes.
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS wallet_delegated_child_wallets (
                allocation_id TEXT PRIMARY KEY,
                parent_agent_id TEXT NOT NULL,
                child_did TEXT NOT NULL,
                amount TEXT NOT NULL,
                currency TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'active'
                    CHECK (state IN ('active', 'released')),
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # Existing durable allocations predate the child-release fence. Add it
        # before any mutation so an upgraded parent cannot credit itself from a
        # child that remains spendable after release.
        cursor = await db.execute("PRAGMA table_info(wallet_delegated_child_wallets)")
        child_wallet_columns = {str(row[1]) for row in await cursor.fetchall()}
        if "state" not in child_wallet_columns:
            await db.execute(
                """ALTER TABLE wallet_delegated_child_wallets
                   ADD COLUMN state TEXT NOT NULL DEFAULT 'active'
                   CHECK (state IN ('active', 'released'))"""
            )
        # The added column defaults old rows to ``active``.  A parent allocation
        # may already have committed its refund, though, so preserve that
        # terminal fact before any upgraded child can spend or replay release.
        # Repeating this reconciliation is safe: only parent-released rows are
        # fenced, and a row already marked ``released`` is left unchanged.
        await db.execute(
            """UPDATE wallet_delegated_child_wallets AS child
                   SET state = 'released', updated_at = CURRENT_TIMESTAMP
                 WHERE child.state = 'active'
                   AND EXISTS (
                       SELECT 1
                         FROM wallet_delegated_allocations AS allocation
                        WHERE allocation.allocation_id = child.allocation_id
                          AND allocation.agent_id = child.parent_agent_id
                          AND allocation.state = 'released'
                   )"""
        )

    async def _delegated_child_spending_is_fenced(
        self, db: aiosqlite.Connection
    ) -> bool:
        """Whether this wallet was durably released back to its parent.

        A delegated child is a single-purpose wallet. Once its allocation is
        released, no later top-up or stale process-local snapshot may make it
        spendable again. The release transaction sets this fence before it
        commits the parent credit; every debit path reads the same authority
        while holding SQLite's writer.
        """

        cursor = await db.execute(
            """SELECT 1
                 FROM wallet_delegated_child_wallets AS child
                 JOIN wallet_delegated_allocations AS allocation
                   ON allocation.allocation_id = child.allocation_id
                  AND allocation.agent_id = child.parent_agent_id
                WHERE child.child_did = ?
                  AND child.state = 'released'
                  AND allocation.state = 'released'
                LIMIT 1""",
            (self.agent_id,),
        )
        return await cursor.fetchone() is not None

    @staticmethod
    def _delegated_allocation_id(value: object) -> str:
        if not isinstance(value, str) or not value or len(value) > 512:
            raise ValueError("delegated allocation ID is invalid")
        return value

    @staticmethod
    def _delegated_allocation_child(value: object) -> str:
        if not isinstance(value, str) or not value or len(value) > 512:
            raise ValueError("delegated allocation child DID is invalid")
        return value

    async def _reserve_delegated_allocation_in_transaction(
        self,
        db: aiosqlite.Connection,
        *,
        allocation_id: str,
        child_did: str,
        amount: Decimal,
        memo: str,
        currency: Currency,
    ) -> tuple[bool, Dict[Currency, Dict[str, Decimal]], Decimal | None, bool]:
        """Reserve one allocation while the caller owns SQLite's writer.

        Returns ``(success, balances, new_parent_balance, created)``.  Both the
        ordinary reserve API and the Core-facing child provisioner use this one
        transaction primitive so their idempotency and parameter-drift rules
        cannot diverge.
        """

        cursor = await db.execute(
            """SELECT child_did, amount, memo, currency, state
               FROM wallet_delegated_allocations
               WHERE allocation_id = ? AND agent_id = ?""",
            (allocation_id, self.agent_id),
        )
        row = await cursor.fetchone()
        if row is not None:
            if (
                row[0] != child_did
                or Decimal(row[1]) != amount
                or row[2] != memo
                or row[3] != currency.value
            ):
                raise ValueError("delegated allocation ID was reused with different parameters")
            if row[4] != "held":
                raise ValueError("delegated allocation was already released")
            balances = await self._balances_for_update(db, seed_if_missing=True)
            return True, balances, None, False

        balances = await self._balances_for_update(db, seed_if_missing=True)
        current = balances[currency]["main"]
        if current < amount:
            return False, balances, None, False
        new_balance = current - amount
        balances[currency]["main"] = new_balance
        await db.execute(
            """UPDATE wallet_balances SET balance = ?, updated_at = CURRENT_TIMESTAMP
               WHERE agent_id = ? AND currency = ? AND balance_type = 'main'""",
            (str(new_balance), self.agent_id, currency.value),
        )
        if currency is Currency.FIL:
            await db.execute(
                """INSERT INTO wallet_state
                       (agent_id, main_balance, audit_balance, updated_at)
                   VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                   ON CONFLICT(agent_id) DO UPDATE SET
                       main_balance = excluded.main_balance,
                       audit_balance = excluded.audit_balance,
                       updated_at = CURRENT_TIMESTAMP""",
                (
                    self.agent_id,
                    str(new_balance),
                    str(balances[Currency.FIL]["audit"]),
                ),
            )
        await db.execute(
            """INSERT INTO wallet_delegated_allocations
                   (allocation_id, agent_id, child_did, amount, memo, currency, state)
               VALUES (?, ?, ?, ?, ?, ?, 'held')""",
            (allocation_id, self.agent_id, child_did, str(amount), memo, currency.value),
        )
        await db.execute(
            """INSERT INTO wallet_transactions
                   (agent_id, transaction_type, currency, amount, memo, new_balance)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                self.agent_id,
                f"delegated_allocation_hold_{currency.value}",
                currency.value,
                str(amount),
                memo,
                str(new_balance),
            ),
        )
        return True, balances, new_balance, True

    async def reserve_delegated_allocation(
        self,
        *,
        allocation_id: str,
        child_did: str,
        amount: Decimal,
        memo: str,
        currency: object,
    ) -> bool:
        """Atomically create one parent-side delegated-budget hold.

        ``allocation_id`` is the idempotency key supplied by Core before it
        constructs a child.  Repeating the exact call observes the original
        hold; parameter drift or a released ID fails closed rather than taking
        a second hold for an ambiguous child construction retry.
        """

        db_path = self._require_durable_intent_storage()
        allocation_id = self._delegated_allocation_id(allocation_id)
        child_did = self._delegated_allocation_child(child_did)
        if not isinstance(memo, str):
            raise ValueError("delegated allocation memo must be a string")
        normalized_amount = self._debit_intent_amount(amount)
        normalized_currency = self._debit_intent_currency(currency)
        await self.initialize()
        async with self._balance_mutation_lock:
            async with aiosqlite.connect(db_path) as db:
                await db.execute("BEGIN IMMEDIATE")
                try:
                    await self._ensure_debit_intent_schema(db)
                    success, balances, new_balance, created = (
                        await self._reserve_delegated_allocation_in_transaction(
                            db,
                            allocation_id=allocation_id,
                            child_did=child_did,
                            amount=normalized_amount,
                            memo=memo,
                            currency=normalized_currency,
                        )
                    )
                    await db.commit()
                except BaseException:
                    await db.rollback()
                    raise
        self._balances = balances
        self._balance_snapshot_at = datetime.now(timezone.utc)
        if created:
            self.transaction_history.append(
                {
                    "type": f"delegated_allocation_hold_{normalized_currency.value}",
                    "currency": normalized_currency.value,
                    "amount": str(normalized_amount),
                    "memo": memo,
                    "new_balance": str(new_balance),
                    "timestamp": self._get_timestamp(),
                }
            )
        return success

    async def reserve_and_provision_delegated_child_wallet(
        self,
        *,
        allocation_id: str,
        child_did: str,
        amount: Decimal,
        memo: str,
        currency: object,
    ) -> "WalletAgent | None":
        """Atomically hold a budget and create its durable child wallet.

        Core deliberately knows only this provider capability.  The provider
        chooses the durable child storage layout and commits the parent hold,
        child main balance, and idempotency record in one SQLite transaction.
        Retrying the same allocation returns a wallet on the same durable path
        without taking a second hold or crediting the child twice.
        """

        db_path = self._require_durable_intent_storage()
        allocation_id = self._delegated_allocation_id(allocation_id)
        child_did = self._delegated_allocation_child(child_did)
        if not isinstance(memo, str):
            raise ValueError("delegated allocation memo must be a string")
        normalized_amount = self._debit_intent_amount(amount)
        normalized_currency = self._debit_intent_currency(currency)
        await self.initialize()

        async with self._balance_mutation_lock:
            async with aiosqlite.connect(db_path) as db:
                await db.execute("BEGIN IMMEDIATE")
                try:
                    await self._ensure_debit_intent_schema(db)
                    success, balances, new_balance, created = (
                        await self._reserve_delegated_allocation_in_transaction(
                            db,
                            allocation_id=allocation_id,
                            child_did=child_did,
                            amount=normalized_amount,
                            memo=memo,
                            currency=normalized_currency,
                        )
                    )
                    if not success:
                        await db.commit()
                        self._balances = balances
                        self._balance_snapshot_at = datetime.now(timezone.utc)
                        return None

                    cursor = await db.execute(
                        """SELECT parent_agent_id, child_did, amount, currency
                           FROM wallet_delegated_child_wallets
                           WHERE allocation_id = ?""",
                        (allocation_id,),
                    )
                    provisioned = await cursor.fetchone()
                    if provisioned is not None:
                        if (
                            provisioned[0] != self.agent_id
                            or provisioned[1] != child_did
                            or Decimal(provisioned[2]) != normalized_amount
                            or provisioned[3] != normalized_currency.value
                        ):
                            raise ValueError(
                                "delegated child allocation was reused with different parameters"
                            )
                    else:
                        # Refuse to attach an allocation to an independently
                        # initialized child.  The caller can reconcile that
                        # exceptional case explicitly; silently mixing funds
                        # would violate the allocation's exact ceiling.
                        cursor = await db.execute(
                            "SELECT 1 FROM wallet_balances WHERE agent_id = ? LIMIT 1",
                            (child_did,),
                        )
                        if await cursor.fetchone() is not None:
                            raise ValueError(
                                "delegated child wallet already has durable balances"
                            )
                        child_balances = self._empty_balances()
                        child_balances[normalized_currency]["main"] = normalized_amount
                        for child_currency, split in child_balances.items():
                            for balance_type, child_amount in split.items():
                                await db.execute(
                                    """INSERT INTO wallet_balances
                                           (agent_id, currency, balance_type, balance, updated_at)
                                       VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)""",
                                    (
                                        child_did,
                                        child_currency.value,
                                        balance_type,
                                        str(child_amount),
                                    ),
                                )
                        if normalized_currency is Currency.FIL:
                            child_main = normalized_amount
                            child_audit = Decimal("0")
                        else:
                            child_main = Decimal("0")
                            child_audit = Decimal("0")
                        await db.execute(
                            """INSERT INTO wallet_state
                                   (agent_id, main_balance, audit_balance, updated_at)
                               VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                               ON CONFLICT(agent_id) DO NOTHING""",
                            (child_did, str(child_main), str(child_audit)),
                        )
                        await db.execute(
                            """INSERT INTO wallet_delegated_child_wallets
                                   (allocation_id, parent_agent_id, child_did, amount, currency)
                               VALUES (?, ?, ?, ?, ?)""",
                            (
                                allocation_id,
                                self.agent_id,
                                child_did,
                                str(normalized_amount),
                                normalized_currency.value,
                            ),
                        )
                        await db.execute(
                            """INSERT INTO wallet_transactions
                                   (agent_id, transaction_type, currency, amount, memo, new_balance)
                               VALUES (?, ?, ?, ?, ?, ?)""",
                            (
                                child_did,
                                f"delegated_allocation_child_funding_{normalized_currency.value}",
                                normalized_currency.value,
                                str(normalized_amount),
                                f"delegated allocation {allocation_id}",
                                str(normalized_amount),
                            ),
                        )
                    await db.commit()
                except BaseException:
                    await db.rollback()
                    raise

        self._balances = balances
        self._balance_snapshot_at = datetime.now(timezone.utc)
        if created:
            self.transaction_history.append(
                {
                    "type": f"delegated_allocation_hold_{normalized_currency.value}",
                    "currency": normalized_currency.value,
                    "amount": str(normalized_amount),
                    "memo": memo,
                    "new_balance": str(new_balance),
                    "timestamp": self._get_timestamp(),
                }
            )
        child_wallet = type(self)(
            agent_id=child_did,
            initial_balance=Decimal("0"),
            initial_currency=normalized_currency,
            db_path=db_path,
            cryostasis_threshold_usd=self._cryostasis_threshold_usd,
        )
        await child_wallet.initialize()
        return child_wallet

    async def release_delegated_allocation(
        self, *, allocation_id: str, amount: Decimal, currency: object
    ) -> bool:
        """Atomically and idempotently credit one delegated-budget release."""

        db_path = self._require_durable_intent_storage()
        allocation_id = self._delegated_allocation_id(allocation_id)
        normalized_amount = self._debit_intent_amount(amount)
        normalized_currency = self._debit_intent_currency(currency)
        await self.initialize()
        async with self._balance_mutation_lock:
            async with aiosqlite.connect(db_path) as db:
                await db.execute("BEGIN IMMEDIATE")
                try:
                    await self._ensure_debit_intent_schema(db)
                    cursor = await db.execute(
                        """SELECT amount, currency, state, released_amount
                           FROM wallet_delegated_allocations
                           WHERE allocation_id = ? AND agent_id = ?""",
                        (allocation_id, self.agent_id),
                    )
                    row = await cursor.fetchone()
                    if row is None:
                        raise ValueError("delegated allocation is not owned by this wallet")
                    held_amount = Decimal(row[0])
                    if row[1] != normalized_currency.value:
                        raise ValueError("delegated allocation currency does not match")
                    child_cursor = await db.execute(
                        """SELECT 1 FROM wallet_delegated_child_wallets
                           WHERE allocation_id = ? AND parent_agent_id = ?""",
                        (allocation_id, self.agent_id),
                    )
                    has_durable_child = await child_cursor.fetchone() is not None
                    if has_durable_child and row[2] == "held":
                        raise RuntimeError(
                            "durable delegated child allocations must be released "
                            "through the child-fencing release contract"
                        )
                    if row[2] == "released":
                        if Decimal(row[3]) != normalized_amount:
                            raise ValueError(
                                "delegated allocation release amount does not match"
                            )
                        balances = await self._balances_for_update(
                            db, seed_if_missing=True
                        )
                        await db.commit()
                        self._balances = balances
                        return True
                    if normalized_amount > held_amount:
                        raise ValueError("delegated allocation release exceeds held amount")
                    balances = await self._balances_for_update(db, seed_if_missing=True)
                    new_balance = balances[normalized_currency]["main"] + normalized_amount
                    balances[normalized_currency]["main"] = new_balance
                    await db.execute(
                        """UPDATE wallet_balances SET balance = ?, updated_at = CURRENT_TIMESTAMP
                           WHERE agent_id = ? AND currency = ? AND balance_type = 'main'""",
                        (
                            str(new_balance),
                            self.agent_id,
                            normalized_currency.value,
                        ),
                    )
                    if normalized_currency is Currency.FIL:
                        await db.execute(
                            """INSERT INTO wallet_state
                                   (agent_id, main_balance, audit_balance, updated_at)
                               VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                               ON CONFLICT(agent_id) DO UPDATE SET
                                   main_balance = excluded.main_balance,
                                   audit_balance = excluded.audit_balance,
                                   updated_at = CURRENT_TIMESTAMP""",
                            (
                                self.agent_id,
                                str(new_balance),
                                str(balances[Currency.FIL]["audit"]),
                            ),
                        )
                    await db.execute(
                        """UPDATE wallet_delegated_allocations
                               SET state = 'released', released_amount = ?,
                                   updated_at = CURRENT_TIMESTAMP
                             WHERE allocation_id = ? AND agent_id = ? AND state = 'held'""",
                        (str(normalized_amount), allocation_id, self.agent_id),
                    )
                    await db.execute(
                        """INSERT INTO wallet_transactions
                               (agent_id, transaction_type, currency, amount, memo, new_balance)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            self.agent_id,
                            f"delegated_allocation_release_{normalized_currency.value}",
                            normalized_currency.value,
                            str(normalized_amount),
                            f"delegated allocation release {allocation_id}",
                            str(new_balance),
                        ),
                    )
                    await db.commit()
                except BaseException:
                    await db.rollback()
                    raise
        self._balances = balances
        self.transaction_history.append(
            {
                "type": f"delegated_allocation_release_{normalized_currency.value}",
                "currency": normalized_currency.value,
                "amount": str(normalized_amount),
                "memo": f"delegated allocation release {allocation_id}",
                "new_balance": str(new_balance),
                "timestamp": self._get_timestamp(),
            }
        )
        return True

    async def release_and_fence_delegated_child_wallet(
        self, *, allocation_id: str, currency: object
    ) -> Decimal:
        """Atomically return a durable child's authoritative unspent balance.

        This is the only release path for children created by
        :meth:`reserve_and_provision_delegated_child_wallet`.  It reads the
        child's main balance while holding the same SQLite writer used by every
        debit, zeros and durably fences that child, credits the parent, and
        records the terminal release in one transaction.  A retry reads the
        recorded amount and cannot issue another parent credit.
        """

        db_path = self._require_durable_intent_storage()
        allocation_id = self._delegated_allocation_id(allocation_id)
        normalized_currency = self._debit_intent_currency(currency)
        await self.initialize()
        created = False
        new_parent_balance: Decimal | None = None
        released_amount: Decimal
        parent_balances: Dict[Currency, Dict[str, Decimal]]
        async with self._balance_mutation_lock:
            async with aiosqlite.connect(db_path) as db:
                await db.execute("BEGIN IMMEDIATE")
                try:
                    await self._ensure_debit_intent_schema(db)
                    cursor = await db.execute(
                        """SELECT child_did, amount, currency, state, released_amount
                           FROM wallet_delegated_allocations
                           WHERE allocation_id = ? AND agent_id = ?""",
                        (allocation_id, self.agent_id),
                    )
                    allocation = await cursor.fetchone()
                    if allocation is None:
                        raise ValueError("delegated allocation is not owned by this wallet")
                    child_did = str(allocation[0])
                    held_amount = Decimal(allocation[1])
                    if allocation[2] != normalized_currency.value:
                        raise ValueError("delegated allocation currency does not match")
                    child_cursor = await db.execute(
                        """SELECT parent_agent_id, child_did, amount, currency, state
                           FROM wallet_delegated_child_wallets
                           WHERE allocation_id = ?""",
                        (allocation_id,),
                    )
                    child = await child_cursor.fetchone()
                    if child is None:
                        raise ValueError(
                            "delegated allocation has no durable child wallet to release"
                        )
                    if (
                        child[0] != self.agent_id
                        or child[1] != child_did
                        or Decimal(child[2]) != held_amount
                        or child[3] != normalized_currency.value
                    ):
                        raise RuntimeError("delegated child allocation ledger is inconsistent")
                    if allocation[3] == "released":
                        if child[4] != "released" or allocation[4] is None:
                            raise RuntimeError("delegated child release ledger is inconsistent")
                        parent_balances = await self._balances_for_update(
                            db, seed_if_missing=True
                        )
                        released_amount = Decimal(allocation[4])
                        await db.commit()
                    else:
                        if child[4] != "active":
                            raise RuntimeError("delegated child release ledger is inconsistent")
                        balance_cursor = await db.execute(
                            """SELECT balance FROM wallet_balances
                               WHERE agent_id = ? AND currency = ? AND balance_type = 'main'""",
                            (child_did, normalized_currency.value),
                        )
                        child_balance_row = await balance_cursor.fetchone()
                        if child_balance_row is None:
                            raise RuntimeError(
                                "delegated child wallet has no authoritative main balance"
                            )
                        released_amount = Decimal(child_balance_row[0])
                        if released_amount < 0:
                            raise RuntimeError("delegated child wallet has an invalid main balance")

                        parent_balances = await self._balances_for_update(
                            db, seed_if_missing=True
                        )
                        new_parent_balance = (
                            parent_balances[normalized_currency]["main"] + released_amount
                        )
                        parent_balances[normalized_currency]["main"] = new_parent_balance
                        await db.execute(
                            """UPDATE wallet_balances SET balance = ?, updated_at = CURRENT_TIMESTAMP
                               WHERE agent_id = ? AND currency = ? AND balance_type = 'main'""",
                            (
                                str(new_parent_balance),
                                self.agent_id,
                                normalized_currency.value,
                            ),
                        )
                        if normalized_currency is Currency.FIL:
                            await db.execute(
                                """INSERT INTO wallet_state
                                       (agent_id, main_balance, audit_balance, updated_at)
                                   VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                                   ON CONFLICT(agent_id) DO UPDATE SET
                                       main_balance = excluded.main_balance,
                                       audit_balance = excluded.audit_balance,
                                       updated_at = CURRENT_TIMESTAMP""",
                                (
                                    self.agent_id,
                                    str(new_parent_balance),
                                    str(parent_balances[Currency.FIL]["audit"]),
                                ),
                            )
                        await db.execute(
                            """UPDATE wallet_balances SET balance = '0', updated_at = CURRENT_TIMESTAMP
                               WHERE agent_id = ? AND currency = ? AND balance_type = 'main'""",
                            (child_did, normalized_currency.value),
                        )
                        if normalized_currency is Currency.FIL:
                            await db.execute(
                                """UPDATE wallet_state
                                       SET main_balance = '0', updated_at = CURRENT_TIMESTAMP
                                     WHERE agent_id = ?""",
                                (child_did,),
                            )
                        await db.execute(
                            """UPDATE wallet_delegated_child_wallets
                                   SET state = 'released', updated_at = CURRENT_TIMESTAMP
                                 WHERE allocation_id = ? AND parent_agent_id = ? AND state = 'active'""",
                            (allocation_id, self.agent_id),
                        )
                        await db.execute(
                            """UPDATE wallet_delegated_allocations
                                   SET state = 'released', released_amount = ?,
                                       updated_at = CURRENT_TIMESTAMP
                                 WHERE allocation_id = ? AND agent_id = ? AND state = 'held'""",
                            (str(released_amount), allocation_id, self.agent_id),
                        )
                        await db.execute(
                            """INSERT INTO wallet_transactions
                                   (agent_id, transaction_type, currency, amount, memo, new_balance)
                               VALUES (?, ?, ?, ?, ?, ?)""",
                            (
                                self.agent_id,
                                f"delegated_allocation_release_{normalized_currency.value}",
                                normalized_currency.value,
                                str(released_amount),
                                f"delegated allocation release {allocation_id}",
                                str(new_parent_balance),
                            ),
                        )
                        await db.execute(
                            """INSERT INTO wallet_transactions
                                   (agent_id, transaction_type, currency, amount, memo, new_balance)
                               VALUES (?, ?, ?, ?, ?, '0')""",
                            (
                                child_did,
                                f"delegated_allocation_child_fence_{normalized_currency.value}",
                                normalized_currency.value,
                                str(released_amount),
                                f"delegated allocation release {allocation_id}",
                            ),
                        )
                        await db.commit()
                        created = True
                except BaseException:
                    await db.rollback()
                    raise
        self._balances = parent_balances
        self._balance_snapshot_at = datetime.now(timezone.utc)
        if created:
            assert new_parent_balance is not None
            self.transaction_history.append(
                {
                    "type": f"delegated_allocation_release_{normalized_currency.value}",
                    "currency": normalized_currency.value,
                    "amount": str(released_amount),
                    "memo": f"delegated allocation release {allocation_id}",
                    "new_balance": str(new_parent_balance),
                    "timestamp": self._get_timestamp(),
                }
            )
        return released_amount

    def _require_durable_intent_storage(self) -> str:
        if not self.db_path:
            # A process-local record would satisfy retries only until the next
            # crash, which is exactly the charge-before-work risk this provider
            # contract exists to remove. Refuse rather than emulate durability.
            raise RuntimeError("durable debit intents require persistent wallet storage")
        return self.db_path

    async def prepare_debit_intent(
        self,
        *,
        idempotency_key: str,
        amount: Decimal,
        memo: str,
        currency: object,
    ) -> str:
        """Durably reserve an idempotent debit before any balance mutation.

        This is the provider boundary consumed by Core's DelegatedWallet.  It
        records immutable intent parameters in SQLite first; a retry with the
        same key returns the original ID, while a parameter mismatch fails
        closed instead of silently charging a different amount.
        """

        db_path = self._require_durable_intent_storage()
        if not isinstance(idempotency_key, str) or not idempotency_key:
            raise ValueError("durable debit intent requires an idempotency key")
        if not isinstance(memo, str):
            raise ValueError("durable debit intent memo must be a string")
        normalized_amount = self._debit_intent_amount(amount)
        normalized_currency = self._debit_intent_currency(currency)
        await self.initialize()

        async with self._debit_intent_lock:
            async with aiosqlite.connect(db_path) as db:
                await db.execute("BEGIN IMMEDIATE")
                try:
                    await self._ensure_debit_intent_schema(db)
                    if await self._delegated_child_spending_is_fenced(db):
                        raise RuntimeError("delegated child wallet has been released")
                    cursor = await db.execute(
                        """SELECT intent_id, amount, memo, currency
                           FROM wallet_debit_intents
                           WHERE agent_id = ? AND idempotency_key = ?""",
                        (self.agent_id, idempotency_key),
                    )
                    row = await cursor.fetchone()
                    if row is not None:
                        if (
                            Decimal(row[1]) != normalized_amount
                            or row[2] != memo
                            or row[3] != normalized_currency.value
                        ):
                            raise ValueError(
                                "durable debit idempotency key was reused with different parameters"
                            )
                        await db.commit()
                        return str(row[0])
                    intent_id = uuid.uuid4().hex
                    await db.execute(
                        """INSERT INTO wallet_debit_intents
                               (intent_id, agent_id, idempotency_key, amount, memo, currency, state)
                           VALUES (?, ?, ?, ?, ?, ?, 'prepared')""",
                        (
                            intent_id,
                            self.agent_id,
                            idempotency_key,
                            str(normalized_amount),
                            memo,
                            normalized_currency.value,
                        ),
                    )
                    await db.commit()
                    return intent_id
                except BaseException:
                    await db.rollback()
                    raise

    async def execute_debit_intent(self, intent_id: str) -> bool:
        """Atomically apply a prepared debit exactly once.

        Balance mutation, transaction audit, and the terminal intent state are
        committed in one SQLite transaction.  A crash before commit leaves the
        intent prepared; a crash after commit makes a retry observe ``applied``
        without a second debit.
        """

        db_path = self._require_durable_intent_storage()
        if not isinstance(intent_id, str) or not intent_id:
            raise ValueError("durable debit intent ID is required")
        await self.initialize()
        async with self._debit_intent_lock:
            async with aiosqlite.connect(db_path) as db:
                await db.execute("BEGIN IMMEDIATE")
                try:
                    await self._ensure_debit_intent_schema(db)
                    cursor = await db.execute(
                        """SELECT amount, memo, currency, state
                           FROM wallet_debit_intents
                           WHERE intent_id = ? AND agent_id = ?""",
                        (intent_id, self.agent_id),
                    )
                    row = await cursor.fetchone()
                    if row is None:
                        raise ValueError("durable debit intent is not owned by this wallet")
                    amount = Decimal(row[0])
                    memo = str(row[1])
                    currency = Currency(row[2])
                    state = str(row[3])
                    if state == "applied":
                        balances = await self._balances_for_update(
                            db, seed_if_missing=True
                        )
                        await db.commit()
                        self._balances = balances
                        return True
                    if state == "rejected":
                        await db.commit()
                        return False

                    # A previous process cannot commit "executing" without
                    # committing its accompanying balance/state change. Treat
                    # a legacy/interrupted marker as safely retryable here.
                    await db.execute(
                        """UPDATE wallet_debit_intents
                           SET state = 'executing', updated_at = CURRENT_TIMESTAMP
                           WHERE intent_id = ? AND agent_id = ?""",
                        (intent_id, self.agent_id),
                    )
                    # Read every split after taking the SQLite writer.  An
                    # ordinary deposit/transfer in another WalletAgent cannot
                    # be overwritten by this intent, and our local cache is
                    # refreshed from the same committed source of truth.
                    balances = await self._balances_for_update(
                        db, seed_if_missing=True
                    )
                    if await self._delegated_child_spending_is_fenced(db):
                        await db.execute(
                            """UPDATE wallet_debit_intents
                               SET state = 'rejected', updated_at = CURRENT_TIMESTAMP
                               WHERE intent_id = ? AND agent_id = ?""",
                            (intent_id, self.agent_id),
                        )
                        await db.commit()
                        self._balances = balances
                        return False
                    balance = balances[currency]["main"]
                    if balance < amount:
                        await db.execute(
                            """UPDATE wallet_debit_intents
                               SET state = 'rejected', updated_at = CURRENT_TIMESTAMP
                               WHERE intent_id = ? AND agent_id = ?""",
                            (intent_id, self.agent_id),
                        )
                        await db.commit()
                        return False

                    new_balance = balance - amount
                    await db.execute(
                        """UPDATE wallet_balances SET balance = ?, updated_at = CURRENT_TIMESTAMP
                           WHERE agent_id = ? AND currency = ? AND balance_type = 'main'""",
                        (str(new_balance), self.agent_id, currency.value),
                    )
                    balances[currency]["main"] = new_balance
                    if currency is Currency.FIL:
                        await db.execute(
                            """INSERT INTO wallet_state
                                   (agent_id, main_balance, audit_balance, updated_at)
                               VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                               ON CONFLICT(agent_id) DO UPDATE SET
                                   main_balance = excluded.main_balance,
                                   updated_at = CURRENT_TIMESTAMP""",
                            (
                                self.agent_id,
                                str(new_balance),
                                str(balances[Currency.FIL]["audit"]),
                            ),
                        )
                    await db.execute(
                        """INSERT INTO wallet_transactions
                               (agent_id, transaction_type, currency, amount, memo, new_balance)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            self.agent_id,
                            f"debit_intent_{currency.value}",
                            currency.value,
                            str(amount),
                            memo,
                            str(new_balance),
                        ),
                    )
                    await db.execute(
                        """UPDATE wallet_debit_intents
                           SET state = 'applied', updated_at = CURRENT_TIMESTAMP
                           WHERE intent_id = ? AND agent_id = ?""",
                        (intent_id, self.agent_id),
                    )
                    await db.commit()
                    self._balances = balances
                    self.transaction_history.append(
                        {
                            "type": "debit_intent",
                            "currency": currency.value,
                            "amount": str(amount),
                            "memo": memo,
                            "new_balance": str(new_balance),
                            "timestamp": self._get_timestamp(),
                        }
                    )
                    return True
                except BaseException:
                    await db.rollback()
                    raise

    async def resolve_debit_intent(self, intent_id: str) -> bool | None:
        """Return a durable terminal outcome, never guessing after a crash."""

        db_path = self._require_durable_intent_storage()
        if not isinstance(intent_id, str) or not intent_id:
            raise ValueError("durable debit intent ID is required")
        await self.initialize()
        async with aiosqlite.connect(db_path) as db:
            await self._ensure_debit_intent_schema(db)
            cursor = await db.execute(
                """SELECT state FROM wallet_debit_intents
                   WHERE intent_id = ? AND agent_id = ?""",
                (intent_id, self.agent_id),
            )
            row = await cursor.fetchone()
        if row is None:
            raise ValueError("durable debit intent is not owned by this wallet")
        state = str(row[0])
        if state == "applied":
            return True
        if state == "rejected":
            return False
        return None

    # =========================================================================
    # Cryostasis Support
    # =========================================================================

    def check_cryostasis_threshold(self) -> bool:
        """
        Check the local snapshot against the cryostasis threshold.

        Returns:
            True if wallet balance is below threshold (cryostasis needed)
        """
        total_usd = self.get_total_balance_usd()
        return total_usd < self._cryostasis_threshold_usd

    def set_cryostasis_threshold(self, threshold_usd: Decimal) -> None:
        """Set the cryostasis threshold in USD."""
        self._cryostasis_threshold_usd = threshold_usd
        logger.info(f"Cryostasis threshold set to: ${threshold_usd}")

    def get_runway_estimate(self, monthly_cost_usd: Decimal) -> Optional[int]:
        """
        Estimate how many months until cryostasis.

        Args:
            monthly_cost_usd: Estimated monthly operating cost

        Returns:
            Number of months until cryostasis, or None if infinite (no costs)
        """
        if monthly_cost_usd <= 0:
            return None  # Infinite runway with no costs

        total_usd = self.get_total_balance_usd()
        buffer = self._cryostasis_threshold_usd
        available = total_usd - buffer

        if available <= 0:
            return 0

        return int(available / monthly_cost_usd)

    # =========================================================================
    # Filecoin Testnet Integration
    # =========================================================================

    @property
    def filecoin_address(self) -> Optional[str]:
        """
        Get the on-chain Filecoin address for this wallet.

        Returns:
            Filecoin address (t1... for testnet) or None if not set
        """
        return getattr(self, '_filecoin_address', None)

    async def set_filecoin_address(self, address: str) -> None:
        """
        Configure on-chain Filecoin address for this wallet.

        This links the internal wallet to an on-chain address,
        enabling balance sync and transaction tracking.

        Args:
            address: Filecoin address (t1... or f1...)
        """
        self._filecoin_address = address
        self._filecoin_adapter = None  # Will be created on first sync

        logger.info(f"Filecoin address configured: {address}")

        # Persist to database
        if self.db_path:
            await self._save_filecoin_address_to_db()

    async def _save_filecoin_address_to_db(self) -> None:
        """Persist Filecoin address to database."""
        if not self.db_path or not self._filecoin_address:
            return
        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("""
                    CREATE TABLE IF NOT EXISTS wallet_config (
                        agent_id TEXT PRIMARY KEY,
                        filecoin_address TEXT,
                        filecoin_network TEXT DEFAULT 'calibration',
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                await db.execute(
                    """INSERT OR REPLACE INTO wallet_config
                       (agent_id, filecoin_address, updated_at)
                       VALUES (?, ?, CURRENT_TIMESTAMP)""",
                    (self.agent_id, self._filecoin_address)
                )
                await db.commit()
        except (OSError, IOError) as e:
            logger.error(f"Failed to save Filecoin address: {e}")
        except Exception as e:
            logger.error(f"Failed to save Filecoin address: {e}", exc_info=True)

    async def _load_filecoin_address_from_db(self) -> bool:
        """Load Filecoin address from database."""
        if not self.db_path:
            return False
        try:
            async with aiosqlite.connect(self.db_path) as db:
                cursor = await db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='wallet_config'"
                )
                if not await cursor.fetchone():
                    return False

                cursor = await db.execute(
                    "SELECT filecoin_address FROM wallet_config WHERE agent_id = ?",
                    (self.agent_id,)
                )
                row = await cursor.fetchone()
                if row and row[0]:
                    self._filecoin_address = row[0]
                    return True
        except (OSError, IOError) as e:
            logger.warning(f"Failed to load Filecoin address: {e}")
        except Exception as e:
            logger.warning(f"Failed to load Filecoin address: {e}", exc_info=True)
        return False

    async def sync_on_chain_balance(self) -> bool:
        """
        Sync wallet FIL balance with on-chain Filecoin balance.

        Queries the Filecoin Calibration testnet for the actual balance
        and updates the internal wallet to match.

        Note: Only syncs FIL currency. Other currencies (USDC, USDT)
        remain internally tracked.

        Returns:
            True if sync successful
        """
        if not self._filecoin_address:
            logger.warning("No Filecoin address configured for sync")
            return False

        # Lazy-load the adapter
        if not hasattr(self, '_filecoin_adapter') or self._filecoin_adapter is None:
            from .filecoin_testnet import FilecoinTestnetAdapter
            self._filecoin_adapter = FilecoinTestnetAdapter(
                wallet_address=self._filecoin_address
            )

        try:
            on_chain_balance = await self._filecoin_adapter.get_balance()

            current_total, _ = await self._set_currency_total_from_external_source(
                currency=Currency.FIL,
                total=on_chain_balance,
                transaction_type="sync_FIL",
                memo="on-chain balance sync",
            )
            difference = on_chain_balance - current_total
            if difference > 0:
                logger.info(
                    f"On-chain sync: detected deposit of {difference} FIL. "
                    f"Balance: {current_total} -> {on_chain_balance}"
                )
            elif difference < 0:
                logger.info(
                    f"On-chain sync: detected withdrawal of {abs(difference)} FIL. "
                    f"Balance: {current_total} -> {on_chain_balance}"
                )

            self._last_sync = datetime.now(timezone.utc)
            return True

        except (ConnectionError, TimeoutError, OSError) as e:
            logger.error(f"Failed to sync on-chain balance: {e}")
            return False
        except (ValueError, TypeError, KeyError) as e:
            logger.error(f"Failed to sync on-chain balance: {e}")
            return False
        except Exception as e:
            logger.error(f"Failed to sync on-chain balance: {e}", exc_info=True)
            return False

    async def get_on_chain_balance(self) -> Optional[Decimal]:
        """
        Query current on-chain FIL balance without updating internal state.

        Returns:
            On-chain balance in FIL or None if unavailable
        """
        if not self._filecoin_address:
            return None

        # Lazy-load the adapter
        if not hasattr(self, '_filecoin_adapter') or self._filecoin_adapter is None:
            from .filecoin_testnet import FilecoinTestnetAdapter
            self._filecoin_adapter = FilecoinTestnetAdapter(
                wallet_address=self._filecoin_address
            )

        try:
            return await self._filecoin_adapter.get_balance()
        except (ConnectionError, TimeoutError, OSError) as e:
            logger.error(f"Failed to query on-chain balance: {e}")
            return None
        except Exception as e:
            logger.error(f"Failed to query on-chain balance: {e}", exc_info=True)
            return None

    # =========================================================================
    # Status and Reporting
    # =========================================================================

    def get_status(self) -> Dict:
        """Get status from the local snapshot without blocking the event loop."""
        status = {
            "agent_id": self.agent_id,
            "balances": self.get_all_balances(),
            "total_usd": str(self.get_total_balance_usd()),
            "cryostasis_threshold_usd": str(self._cryostasis_threshold_usd),
            "below_cryostasis_threshold": self.check_cryostasis_threshold(),
            "exchange_rates": {
                currency.value: str(rate)
                for currency, rate in self._exchange_rates.items()
            },
            "recent_transactions": self.transaction_history[-10:],
            "transaction_count": len(self.transaction_history),
            "main_balance": str(self.get_balance(Currency.FIL, "main")),
            "audit_balance": str(self.get_balance(Currency.FIL, "audit")),
            "total_balance": str(self.get_total_balance(Currency.FIL)),
            "balance_snapshot_at": (
                self._balance_snapshot_at.isoformat()
                if self._balance_snapshot_at is not None
                else None
            ),
            "balance_snapshot_source": "memory" if not self.db_path else "sqlite_snapshot",
        }

        # Add Filecoin testnet info
        if hasattr(self, '_filecoin_address') and self._filecoin_address:
            status["filecoin_address"] = self._filecoin_address
            status["last_sync"] = (
                self._last_sync.isoformat() if hasattr(self, '_last_sync') and self._last_sync else None
            )

        return status

    # =========================================================================
    # Database Persistence (Async)
    # =========================================================================

    async def _load_from_db(self) -> bool:
        """Load wallet state from database."""
        if not self.db_path:
            return False
        try:
            async with aiosqlite.connect(self.db_path) as db:
                # Check if multi-currency table exists
                cursor = await db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='wallet_balances'"
                )
                if await cursor.fetchone():
                    # Load multi-currency balances
                    cursor = await db.execute(
                        """SELECT currency, balance_type, balance
                           FROM wallet_balances WHERE agent_id = ?""",
                        (self.agent_id,)
                    )
                    rows = await cursor.fetchall()
                    if rows:
                        for row in rows:
                            currency = Currency(row[0])
                            balance_type = row[1]
                            balance = Decimal(row[2])
                            self._balances[currency][balance_type] = balance
                        return True

                # Fall back to legacy table
                cursor = await db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='wallet_state'"
                )
                if await cursor.fetchone():
                    cursor = await db.execute(
                        "SELECT main_balance, audit_balance FROM wallet_state WHERE agent_id = ?",
                        (self.agent_id,)
                    )
                    row = await cursor.fetchone()
                    if row:
                        self._balances[Currency.FIL]["main"] = Decimal(row[0])
                        self._balances[Currency.FIL]["audit"] = Decimal(row[1])

                        # Load transaction history
                        cursor = await db.execute(
                            """SELECT transaction_type, amount, memo, new_balance, created_at
                               FROM wallet_transactions
                               WHERE agent_id = ?
                               ORDER BY created_at DESC LIMIT 100""",
                            (self.agent_id,)
                        )
                        rows = await cursor.fetchall()
                        self.transaction_history = [
                            {
                                "type": r[0],
                                "amount": r[1],
                                "memo": r[2],
                                "new_balance": r[3],
                                "timestamp": r[4],
                            }
                            for r in rows
                        ]
                        return True
        except (OSError, IOError) as e:
            logger.warning(f"Failed to load wallet state: {e}")
        except Exception as e:
            logger.warning(f"Failed to load wallet state: {e}", exc_info=True)
        return False

    async def _save_to_db(self) -> bool:
        """Refresh the cache; stale snapshots must never be written back.

        Retained as a compatibility hook for callers that used it as a final
        flush.  All balance mutations now commit in their own transaction, so
        shutdown can only synchronize its cache with SQLite.
        """
        if not self.db_path:
            return False
        try:
            await self._load_or_seed_persistent_state()
            return True
        except (OSError, IOError) as e:
            logger.error(f"Failed to save wallet state: {e}")
            return False
        except Exception as e:
            logger.error(f"Failed to save wallet state: {e}", exc_info=True)
            return False

    async def _record_transaction(
        self,
        tx_type: str,
        amount: Decimal,
        memo: str,
        new_balance: Decimal,
        currency: Currency = Currency.FIL,
    ) -> None:
        """Record a transaction to database."""
        if not self.db_path:
            return
        try:
            async with aiosqlite.connect(self.db_path) as db:
                # Create transactions table if needed
                await db.execute("""
                    CREATE TABLE IF NOT EXISTS wallet_transactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        agent_id TEXT,
                        transaction_type TEXT,
                        currency TEXT DEFAULT 'FIL',
                        amount TEXT,
                        memo TEXT,
                        new_balance TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

                await db.execute(
                    """INSERT INTO wallet_transactions
                       (agent_id, transaction_type, currency, amount, memo, new_balance)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (self.agent_id, tx_type, currency.value, str(amount), memo, str(new_balance))
                )
                await db.commit()
        except (OSError, IOError) as e:
            logger.error(f"Failed to record transaction: {e}")
        except Exception as e:
            logger.error(f"Failed to record transaction: {e}", exc_info=True)

    def _get_timestamp(self) -> str:
        """Get current timestamp in ISO format."""
        return datetime.now(timezone.utc).isoformat()


# Convenience function for creating wallets
async def create_wallet(
    agent_id: str = "default",
    initial_balance: Decimal = Decimal("100.0"),
    currency: Currency = Currency.FIL,
    db_path: Optional[str] = None,
) -> WalletAgent:
    """
    Create a new WalletAgent.

    Args:
        agent_id: Agent identifier
        initial_balance: Starting balance
        currency: Initial currency
        db_path: Optional SQLite database path

    Returns:
        Configured WalletAgent
    """
    wallet = WalletAgent(
        agent_id=agent_id,
        initial_balance=initial_balance,
        initial_currency=currency,
        db_path=db_path,
    )
    await wallet.initialize()
    return wallet


# Import WalletFeature at bottom to avoid circular imports
# This allows feature discovery to find WalletFeature when importing features.wallet.feature
from .wallet_feature import WalletFeature

__all__ = ["WalletAgent", "Currency", "WalletFeature", "create_wallet"]
