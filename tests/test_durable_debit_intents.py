"""Regression coverage for Core's delegated-wallet durable debit contract."""

import asyncio
from decimal import Decimal

import aiosqlite
import pytest

from kestrel_feature_wallet import Currency, WalletAgent


@pytest.mark.asyncio
async def test_debit_intent_survives_prepare_crash_and_executes_once(tmp_path):
    db_path = str(tmp_path / "wallet.db")
    first = WalletAgent(
        agent_id="did:test:parent", initial_balance=Decimal("100"), db_path=db_path
    )
    await first.initialize()
    intent_id = await first.prepare_debit_intent(
        idempotency_key="allocation-1:spend-1",
        amount=Decimal("10"),
        memo="child work",
        currency=Currency.FIL,
    )

    # Simulate a process loss after durable prepare but before execution.
    recovered = WalletAgent(
        agent_id="did:test:parent", initial_balance=Decimal("999"), db_path=db_path
    )
    await recovered.initialize()
    assert await recovered.resolve_debit_intent(intent_id) is None
    assert await recovered.execute_debit_intent(intent_id) is True

    # A retry after a crash immediately after commit sees the terminal record
    # and cannot debit the parent again.
    retried = WalletAgent(
        agent_id="did:test:parent", initial_balance=Decimal("999"), db_path=db_path
    )
    await retried.initialize()
    assert await retried.execute_debit_intent(intent_id) is True
    assert await retried.resolve_debit_intent(intent_id) is True
    assert retried.get_balance(Currency.FIL, "main") == Decimal("80")

    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            "SELECT COUNT(*) FROM wallet_transactions WHERE transaction_type = 'debit_intent_FIL'"
        )
        assert (await cursor.fetchone())[0] == 1


@pytest.mark.asyncio
async def test_debit_intent_prepare_is_idempotent_and_rejects_parameter_drift(tmp_path):
    wallet = WalletAgent(
        agent_id="did:test:parent", initial_balance=Decimal("100"), db_path=str(tmp_path / "wallet.db")
    )
    await wallet.initialize()
    first = await wallet.prepare_debit_intent(
        idempotency_key="allocation-1:spend-2",
        amount=Decimal("5"),
        memo="same work",
        currency=Currency.FIL,
    )
    assert await wallet.prepare_debit_intent(
        idempotency_key="allocation-1:spend-2",
        amount=Decimal("5"),
        memo="same work",
        currency=Currency.FIL,
    ) == first
    with pytest.raises(ValueError, match="different parameters"):
        await wallet.prepare_debit_intent(
            idempotency_key="allocation-1:spend-2",
            amount=Decimal("6"),
            memo="same work",
            currency=Currency.FIL,
        )


@pytest.mark.asyncio
async def test_debit_intent_records_insufficient_funds_as_terminal_not_applied(tmp_path):
    wallet = WalletAgent(
        agent_id="did:test:parent", initial_balance=Decimal("10"), db_path=str(tmp_path / "wallet.db")
    )
    await wallet.initialize()
    intent_id = await wallet.prepare_debit_intent(
        idempotency_key="allocation-1:spend-3",
        amount=Decimal("10"),
        memo="too expensive",
        currency=Currency.FIL,
    )
    assert await wallet.execute_debit_intent(intent_id) is False
    assert await wallet.resolve_debit_intent(intent_id) is False
    assert await wallet.execute_debit_intent(intent_id) is False
    assert wallet.get_balance(Currency.FIL, "main") == Decimal("9")


@pytest.mark.asyncio
async def test_debit_intent_migrates_legacy_wallet_state_within_the_debit_transaction(tmp_path):
    """A pre-multi-currency production wallet remains safe to debit."""

    db_path = str(tmp_path / "legacy-wallet.db")
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """CREATE TABLE wallet_state (
                   agent_id TEXT PRIMARY KEY, main_balance TEXT, audit_balance TEXT,
                   updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"""
        )
        await db.execute(
            """CREATE TABLE wallet_transactions (
                   id INTEGER PRIMARY KEY AUTOINCREMENT, agent_id TEXT,
                   transaction_type TEXT, currency TEXT DEFAULT 'FIL', amount TEXT,
                   memo TEXT, new_balance TEXT,
                   created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"""
        )
        await db.execute(
            "INSERT INTO wallet_state (agent_id, main_balance, audit_balance) VALUES (?, ?, ?)",
            ("did:test:legacy", "25", "5"),
        )
        await db.commit()

    wallet = WalletAgent(
        agent_id="did:test:legacy", initial_balance=Decimal("999"), db_path=db_path
    )
    await wallet.initialize()
    intent_id = await wallet.prepare_debit_intent(
        idempotency_key="legacy-allocation:spend-1",
        amount=Decimal("7"),
        memo="legacy child work",
        currency=Currency.FIL,
    )

    assert await wallet.execute_debit_intent(intent_id) is True
    assert wallet.get_balance(Currency.FIL, "main") == Decimal("18")
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            "SELECT balance FROM wallet_balances WHERE agent_id = ? AND currency = 'FIL' "
            "AND balance_type = 'main'",
            ("did:test:legacy",),
        )
        assert (await cursor.fetchone())[0] == "18"
        cursor = await db.execute(
            "SELECT main_balance FROM wallet_state WHERE agent_id = ?", ("did:test:legacy",)
        )
        assert (await cursor.fetchone())[0] == "18"


@pytest.mark.asyncio
async def test_ordinary_mutations_and_durable_intent_share_one_sqlite_writer(tmp_path):
    """A stale legacy cache cannot overwrite a committed intent debit."""

    db_path = str(tmp_path / "mixed-writers.db")
    first = WalletAgent(
        agent_id="did:test:mixed", initial_balance=Decimal("100"), db_path=db_path
    )
    second = WalletAgent(
        agent_id="did:test:mixed", initial_balance=Decimal("999"), db_path=db_path
    )
    await first.initialize()
    await second.initialize()
    intent_id = await first.prepare_debit_intent(
        idempotency_key="mixed-allocation:spend-1",
        amount=Decimal("10"),
        memo="delegated work",
        currency=Currency.FIL,
    )

    intent_result, transfer_result, deposit_result = await asyncio.gather(
        first.execute_debit_intent(intent_id),
        second.transfer(Decimal("3"), "ordinary transfer"),
        second.deposit(Decimal("5"), memo="ordinary deposit"),
    )
    assert (intent_result, transfer_result, deposit_result) == (True, True, True)

    # Initial main is 90. Every durable mutation was read-modify-written under
    # BEGIN IMMEDIATE, so all three deltas survive regardless of interleaving.
    recovered = WalletAgent(
        agent_id="did:test:mixed", initial_balance=Decimal("1"), db_path=db_path
    )
    await recovered.initialize()
    assert recovered.get_balance(Currency.FIL, "main") == Decimal("82")
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            "SELECT COUNT(*) FROM wallet_transactions WHERE agent_id = ?",
            ("did:test:mixed",),
        )
        assert (await cursor.fetchone())[0] == 3


@pytest.mark.asyncio
async def test_delegated_allocation_hold_and_release_are_durable_and_idempotent(tmp_path):
    """A restarted parent can safely repeat either side of an allocation."""

    db_path = str(tmp_path / "delegated-allocation.db")
    first = WalletAgent(
        agent_id="did:test:allocation-parent",
        initial_balance=Decimal("100"),
        db_path=db_path,
    )
    await first.initialize()
    hold = {
        "allocation_id": "allocation-1",
        "child_did": "did:test:child",
        "amount": Decimal("30"),
        "memo": "budget hold for child did:test:child",
        "currency": Currency.FIL,
    }
    assert await first.reserve_delegated_allocation(**hold) is True
    # A retried construction request sees the original hold, not a second debit.
    assert await first.reserve_delegated_allocation(**hold) is True
    assert first.get_balance(Currency.FIL, "main") == Decimal("60")

    restarted = WalletAgent(
        agent_id="did:test:allocation-parent",
        initial_balance=Decimal("999"),
        db_path=db_path,
    )
    await restarted.initialize()
    assert await restarted.release_delegated_allocation(
        allocation_id="allocation-1", amount=Decimal("20"), currency=Currency.FIL
    ) is True

    # Simulate a caller crash after the commit but before it observes True.
    retried = WalletAgent(
        agent_id="did:test:allocation-parent",
        initial_balance=Decimal("999"),
        db_path=db_path,
    )
    await retried.initialize()
    assert await retried.release_delegated_allocation(
        allocation_id="allocation-1", amount=Decimal("20"), currency=Currency.FIL
    ) is True
    assert retried.get_balance(Currency.FIL, "main") == Decimal("80")
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            "SELECT state, released_amount FROM wallet_delegated_allocations "
            "WHERE allocation_id = ?",
            ("allocation-1",),
        )
        assert await cursor.fetchone() == ("released", "20")
        cursor = await db.execute(
            "SELECT COUNT(*) FROM wallet_transactions WHERE agent_id = ?",
            ("did:test:allocation-parent",),
        )
        assert (await cursor.fetchone())[0] == 2
