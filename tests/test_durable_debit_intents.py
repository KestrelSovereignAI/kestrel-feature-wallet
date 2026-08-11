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


@pytest.mark.asyncio
async def test_sparse_modern_rows_merge_legacy_fil_before_materializing_missing_splits(tmp_path):
    """A partial multi-currency migration must not erase legacy FIL reserves."""

    db_path = str(tmp_path / "mixed-schema-wallet.db")
    agent_id = "did:test:mixed-schema"
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """CREATE TABLE wallet_state (
                   agent_id TEXT PRIMARY KEY, main_balance TEXT, audit_balance TEXT,
                   updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"""
        )
        await db.execute(
            """CREATE TABLE wallet_balances (
                   agent_id TEXT, currency TEXT, balance_type TEXT, balance TEXT,
                   updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                   PRIMARY KEY (agent_id, currency, balance_type))"""
        )
        await db.execute(
            "INSERT INTO wallet_state (agent_id, main_balance, audit_balance) VALUES (?, ?, ?)",
            (agent_id, "25", "5"),
        )
        # This row is enough to trigger the old sparse-row branch, but it says
        # nothing about the legacy FIL split.
        await db.execute(
            """INSERT INTO wallet_balances (agent_id, currency, balance_type, balance)
               VALUES (?, 'USDC', 'main', '7')""",
            (agent_id,),
        )
        await db.commit()

    wallet = WalletAgent(agent_id=agent_id, initial_balance=Decimal("999"), db_path=db_path)
    await wallet.initialize()

    assert wallet.get_balance(Currency.FIL, "main") == Decimal("25")
    assert wallet.get_balance(Currency.FIL, "audit") == Decimal("5")
    assert wallet.get_balance(Currency.USDC, "main") == Decimal("7")
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            """SELECT balance FROM wallet_balances
               WHERE agent_id = ? AND currency = 'FIL' AND balance_type = 'main'""",
            (agent_id,),
        )
        assert await cursor.fetchone() == ("25",)
        cursor = await db.execute(
            """SELECT balance FROM wallet_balances
               WHERE agent_id = ? AND currency = 'FIL' AND balance_type = 'audit'""",
            (agent_id,),
        )
        assert await cursor.fetchone() == ("5",)


@pytest.mark.asyncio
async def test_durable_allocation_provisions_child_wallet_atomically_and_idempotently(tmp_path):
    """The child gets persistent storage and its full main allocation on retry."""

    db_path = str(tmp_path / "delegated-child.db")
    parent = WalletAgent(
        agent_id="did:test:parent", initial_balance=Decimal("100"), db_path=db_path
    )
    await parent.initialize()
    kwargs = {
        "allocation_id": "allocation-child-1",
        "child_did": "did:test:child",
        "amount": Decimal("30"),
        "memo": "budget hold for child did:test:child",
        "currency": Currency.FIL,
    }

    child = await parent.reserve_and_provision_delegated_child_wallet(**kwargs)
    assert child is not None
    assert child.db_path == db_path
    assert child.get_balance(Currency.FIL, "main") == Decimal("30")
    assert parent.get_balance(Currency.FIL, "main") == Decimal("60")

    restarted_parent = WalletAgent(
        agent_id="did:test:parent", initial_balance=Decimal("999"), db_path=db_path
    )
    await restarted_parent.initialize()
    retried_child = await restarted_parent.reserve_and_provision_delegated_child_wallet(
        **kwargs
    )
    assert retried_child is not None
    assert retried_child.db_path == db_path
    assert retried_child.get_balance(Currency.FIL, "main") == Decimal("30")
    assert restarted_parent.get_balance(Currency.FIL, "main") == Decimal("60")
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            "SELECT COUNT(*) FROM wallet_delegated_child_wallets WHERE allocation_id = ?",
            ("allocation-child-1",),
        )
        assert await cursor.fetchone() == (1,)


@pytest.mark.asyncio
async def test_durable_provisioning_uses_atomic_reserve_after_cross_instance_deposit(tmp_path):
    """A stale parent snapshot cannot reject an exact funded retry in Core."""

    db_path = str(tmp_path / "delegated-child-cross-instance.db")
    depositor = WalletAgent(
        agent_id="did:test:cross-parent", initial_balance=Decimal("0"), db_path=db_path
    )
    stale_provisioner = WalletAgent(
        agent_id="did:test:cross-parent", initial_balance=Decimal("999"), db_path=db_path
    )
    await depositor.initialize()
    await stale_provisioner.initialize()
    assert stale_provisioner.can_afford(Decimal("30"), Currency.FIL) is False

    # Another process deposits exactly the requested budget. The provisioner
    # must not use its stale synchronous snapshot before SQLite's reserve.
    assert await depositor.deposit(Decimal("30"), Currency.FIL) is True
    kwargs = {
        "allocation_id": "allocation-cross-instance-1",
        "child_did": "did:test:cross-child",
        "amount": Decimal("30"),
        "memo": "budget hold for child did:test:cross-child",
        "currency": Currency.FIL,
    }
    child = await stale_provisioner.reserve_and_provision_delegated_child_wallet(
        **kwargs
    )
    assert child is not None
    assert child.get_balance(Currency.FIL, "main") == Decimal("30")

    # This is an exact-balance retry after the first reserve consumed the
    # deposit. It reuses the allocation record rather than rejecting the now
    # zero balance or charging again.
    retried = WalletAgent(
        agent_id="did:test:cross-parent", initial_balance=Decimal("999"), db_path=db_path
    )
    await retried.initialize()
    replayed_child = await retried.reserve_and_provision_delegated_child_wallet(**kwargs)
    assert replayed_child is not None
    assert retried.get_balance(Currency.FIL, "main") == Decimal("0")


@pytest.mark.asyncio
async def test_durable_child_release_uses_authoritative_balance_fences_and_retries(tmp_path):
    """Release cannot credit a stale Core spend counter or revive the child."""

    db_path = str(tmp_path / "delegated-child-release.db")
    parent = WalletAgent(
        agent_id="did:test:release-parent",
        initial_balance=Decimal("100"),
        db_path=db_path,
    )
    await parent.initialize()
    child = await parent.reserve_and_provision_delegated_child_wallet(
        allocation_id="allocation-release-1",
        child_did="did:test:release-child",
        amount=Decimal("30"),
        memo="budget hold for child did:test:release-child",
        currency=Currency.FIL,
    )
    assert child is not None
    assert await child.transfer(Decimal("10"), "child work") is True

    # Release from a fresh parent process: only the durable child balance
    # (20), not a volatile allocation.spent value, determines the refund.
    restarted_parent = WalletAgent(
        agent_id="did:test:release-parent",
        initial_balance=Decimal("999"),
        db_path=db_path,
    )
    await restarted_parent.initialize()
    assert await restarted_parent.release_and_fence_delegated_child_wallet(
        allocation_id="allocation-release-1", currency=Currency.FIL
    ) == Decimal("20")
    assert restarted_parent.get_balance(Currency.FIL, "main") == Decimal("80")

    # A crash after commit but before acknowledgement repeats the recorded
    # result without a second parent credit.
    retried_parent = WalletAgent(
        agent_id="did:test:release-parent",
        initial_balance=Decimal("999"),
        db_path=db_path,
    )
    await retried_parent.initialize()
    assert await retried_parent.release_and_fence_delegated_child_wallet(
        allocation_id="allocation-release-1", currency=Currency.FIL
    ) == Decimal("20")
    assert retried_parent.get_balance(Currency.FIL, "main") == Decimal("80")

    # Restarted child handles read the same fence. A stale local snapshot or a
    # post-release top-up cannot authorize another durable debit.
    restarted_child = WalletAgent(
        agent_id="did:test:release-child",
        initial_balance=Decimal("999"),
        db_path=db_path,
    )
    await restarted_child.initialize()
    assert restarted_child.get_balance(Currency.FIL, "main") == Decimal("0")
    assert await restarted_child.deposit(Decimal("5"), Currency.FIL) is True
    assert await restarted_child.transfer(Decimal("1"), "late child work") is False
    with pytest.raises(RuntimeError, match="has been released"):
        await restarted_child.prepare_debit_intent(
            idempotency_key="late-child-spend",
            amount=Decimal("1"),
            memo="late child work",
            currency=Currency.FIL,
        )

    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            """SELECT state, released_amount FROM wallet_delegated_allocations
               WHERE allocation_id = ?""",
            ("allocation-release-1",),
        )
        assert await cursor.fetchone() == ("released", "20")
        cursor = await db.execute(
            """SELECT state FROM wallet_delegated_child_wallets
               WHERE allocation_id = ?""",
            ("allocation-release-1",),
        )
        assert await cursor.fetchone() == ("released",)


@pytest.mark.asyncio
async def test_upgrade_fences_already_refunded_child_and_replays_release_without_credit(tmp_path):
    """Adding the child state column preserves a pre-upgrade terminal refund."""

    db_path = str(tmp_path / "legacy-released-child.db")
    parent_id = "did:test:legacy-release-parent"
    child_id = "did:test:legacy-release-child"
    allocation_id = "legacy-released-allocation"
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """CREATE TABLE wallet_state (
                   agent_id TEXT PRIMARY KEY, main_balance TEXT, audit_balance TEXT,
                   updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"""
        )
        await db.execute(
            """CREATE TABLE wallet_balances (
                   agent_id TEXT, currency TEXT, balance_type TEXT, balance TEXT,
                   updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                   PRIMARY KEY (agent_id, currency, balance_type))"""
        )
        await db.execute(
            """CREATE TABLE wallet_delegated_allocations (
                   allocation_id TEXT PRIMARY KEY, agent_id TEXT NOT NULL,
                   child_did TEXT NOT NULL, amount TEXT NOT NULL, memo TEXT NOT NULL,
                   currency TEXT NOT NULL, state TEXT NOT NULL,
                   released_amount TEXT, created_at TIMESTAMP,
                   updated_at TIMESTAMP)"""
        )
        # This is the schema immediately before ``state`` was added.  The
        # parent refund committed before the process upgraded the child ledger.
        await db.execute(
            """CREATE TABLE wallet_delegated_child_wallets (
                   allocation_id TEXT PRIMARY KEY, parent_agent_id TEXT NOT NULL,
                   child_did TEXT NOT NULL, amount TEXT NOT NULL, currency TEXT NOT NULL,
                   created_at TIMESTAMP, updated_at TIMESTAMP)"""
        )
        await db.executemany(
            """INSERT INTO wallet_state (agent_id, main_balance, audit_balance)
               VALUES (?, ?, '0')""",
            [(parent_id, "90"), (child_id, "30")],
        )
        await db.executemany(
            """INSERT INTO wallet_balances (agent_id, currency, balance_type, balance)
               VALUES (?, 'FIL', 'main', ?)""",
            [(parent_id, "90"), (child_id, "30")],
        )
        await db.execute(
            """INSERT INTO wallet_delegated_allocations
                   (allocation_id, agent_id, child_did, amount, memo, currency, state,
                    released_amount)
               VALUES (?, ?, ?, '30', 'legacy refund', 'FIL', 'released', '30')""",
            (allocation_id, parent_id, child_id),
        )
        await db.execute(
            """INSERT INTO wallet_delegated_child_wallets
                   (allocation_id, parent_agent_id, child_did, amount, currency)
               VALUES (?, ?, ?, '30', 'FIL')""",
            (allocation_id, parent_id, child_id),
        )
        await db.commit()

    child = WalletAgent(agent_id=child_id, initial_balance=Decimal("999"), db_path=db_path)
    await child.initialize()
    assert await child.transfer(Decimal("1"), "late legacy child work") is False
    with pytest.raises(RuntimeError, match="has been released"):
        await child.prepare_debit_intent(
            idempotency_key="legacy-released-child-spend",
            amount=Decimal("1"),
            memo="late legacy child work",
            currency=Currency.FIL,
        )

    parent = WalletAgent(agent_id=parent_id, initial_balance=Decimal("999"), db_path=db_path)
    await parent.initialize()
    # A retry observes the original terminal amount without another parent
    # credit, even though the old child row initially defaulted to active.
    assert await parent.release_and_fence_delegated_child_wallet(
        allocation_id=allocation_id, currency=Currency.FIL
    ) == Decimal("30")
    assert parent.get_balance(Currency.FIL, "main") == Decimal("90")
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            "SELECT state FROM wallet_delegated_child_wallets WHERE allocation_id = ?",
            (allocation_id,),
        )
        assert await cursor.fetchone() == ("released",)


@pytest.mark.asyncio
async def test_cross_process_readers_refresh_before_async_decisions(tmp_path):
    """Sync getters remain snapshots; fresh async helpers observe another writer."""

    db_path = str(tmp_path / "reader-refresh.db")
    first = WalletAgent(agent_id="did:test:readers", initial_balance=Decimal("100"), db_path=db_path)
    second = WalletAgent(agent_id="did:test:readers", initial_balance=Decimal("999"), db_path=db_path)
    await first.initialize()
    await second.initialize()
    second.set_cryostasis_threshold(Decimal("200"))

    assert await first.transfer(Decimal("80"), "first process spend") is True
    # These synchronous calls are explicitly snapshots: no unsafe synchronous
    # SQLite read occurs inside the event loop.
    assert second.get_balance(Currency.FIL, "main") == Decimal("90")
    assert second.can_afford(Decimal("20"), Currency.FIL) is True
    assert second.check_cryostasis_threshold() is False

    assert await second.get_balance_fresh(Currency.FIL, "main") == Decimal("10")
    assert await second.can_afford_fresh(Decimal("20"), Currency.FIL) is False
    assert await second.check_cryostasis_threshold_fresh() is True
    status = await second.get_status_fresh()
    assert Decimal(status["main_balance"]) == Decimal("10")
    assert status["below_cryostasis_threshold"] is True
    assert status["balance_snapshot_source"] == "sqlite_snapshot"
    assert status["balance_snapshot_at"] is not None
    # Final debit enforcement is also authoritative, even if a legacy caller
    # ignored the fresh preflight helper.
    assert await second.transfer(Decimal("20"), "stale reader debit") is False
