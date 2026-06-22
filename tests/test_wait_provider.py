"""Tests for the tx: wait provider (read-only confirmation polling).

These exercise handle parsing and poll classification against a FAKE adapter
and a fake feature accessor — no real web3 / RPC / signing.
"""

import pytest

from kestrel_sdk.tools.waitable import Outcome, WaitStatus
from kestrel_feature_wallet.wait_provider import TxWaitable


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


class FakeTxResult:
    """Mimics the shape TxWaitable reads off a TransactionResult."""

    def __init__(self, success, block_number=None, gas_used=None, error=None):
        self.success = success
        self.block_number = block_number
        self.gas_used = gas_used
        self.error = error


class FakeAdapter:
    """Returns a canned status for get_transaction_status.

    ``status`` may be a FakeTxResult, ``None`` (pending), or an Exception
    instance (raised) to drive the error path.
    """

    def __init__(self, status):
        self._status = status

    async def get_transaction_status(self, tx_hash):
        if isinstance(self._status, Exception):
            raise self._status
        return self._status


class FakeFeature:
    """Fake feature exposing get_chain_adapter(network)."""

    def __init__(self, adapter, expected_network=None):
        self._adapter = adapter
        self._expected_network = expected_network
        self.requested_network = None

    def get_chain_adapter(self, network):
        self.requested_network = network
        if self._expected_network is not None:
            assert network == self._expected_network
        return self._adapter


# --------------------------------------------------------------------------
# Handle parsing
# --------------------------------------------------------------------------


def test_parse_basic():
    network, tx_hash = TxWaitable._parse("ethereum_sepolia:0xabc123")
    assert network == "ethereum_sepolia"
    assert tx_hash == "0xabc123"


def test_parse_splits_on_first_colon_only():
    # tx hashes don't contain colons, but partition-on-first keeps it robust.
    network, tx_hash = TxWaitable._parse("base_sepolia:0xdead:beef")
    assert network == "base_sepolia"
    assert tx_hash == "0xdead:beef"


def test_parse_full_evm_hash():
    h = "0x" + "ab" * 32
    network, tx_hash = TxWaitable._parse(f"polygon_amoy:{h}")
    assert network == "polygon_amoy"
    assert tx_hash == h


@pytest.mark.parametrize("bad", ["", "no_colon_here", ":0xabc", "network:"])
def test_parse_rejects_malformed(bad):
    with pytest.raises(ValueError):
        TxWaitable._parse(bad)


def test_kind_and_signal():
    assert TxWaitable.kind == "tx"
    assert TxWaitable.signal is None


# --------------------------------------------------------------------------
# Poll classification
# --------------------------------------------------------------------------


async def test_poll_pending():
    feature = FakeFeature(FakeAdapter(None), expected_network="ethereum_sepolia")
    wait = TxWaitable(feature)

    status = await wait.poll("ethereum_sepolia:0xabc")

    assert isinstance(status, WaitStatus)
    assert status.outcome is Outcome.PENDING
    assert not status.outcome.is_terminal()
    assert status.data == {"network": "ethereum_sepolia", "tx_hash": "0xabc"}


async def test_poll_success():
    result = FakeTxResult(success=True, block_number=42, gas_used=21000)
    feature = FakeFeature(FakeAdapter(result))
    wait = TxWaitable(feature)

    status = await wait.poll("ethereum_sepolia:0xabc")

    assert status.outcome is Outcome.DONE
    assert status.outcome.is_terminal()
    assert status.data["block_number"] == 42
    assert status.data["gas_used"] == 21000
    assert status.data["error"] is None


async def test_poll_revert():
    result = FakeTxResult(
        success=False, block_number=43, error="Transaction reverted"
    )
    feature = FakeFeature(FakeAdapter(result))
    wait = TxWaitable(feature)

    status = await wait.poll("ethereum_sepolia:0xabc")

    assert status.outcome is Outcome.FAILED
    assert status.outcome.is_terminal()
    assert "reverted" in status.summary.lower()
    assert status.data["error"] == "Transaction reverted"


async def test_poll_no_adapter():
    feature = FakeFeature(adapter=None)
    wait = TxWaitable(feature)

    status = await wait.poll("nonexistent_net:0xabc")

    assert status.outcome is Outcome.FAILED
    assert "no adapter" in status.summary
    assert status.data["network"] == "nonexistent_net"


async def test_poll_malformed_handle():
    feature = FakeFeature(FakeAdapter(None))
    wait = TxWaitable(feature)

    status = await wait.poll("garbage")

    assert status.outcome is Outcome.FAILED
    assert status.data == {"handle": "garbage"}


async def test_poll_transient_rpc_error_stays_pending():
    """codex P2: a transient RPC read failure must NOT terminate the wait —
    the tx may still confirm. Stay PENDING so the engine keeps polling; only
    a mined reverted receipt is a real FAILED."""
    feature = FakeFeature(FakeAdapter(RuntimeError("RPC down")))
    wait = TxWaitable(feature)

    status = await wait.poll("ethereum_sepolia:0xabc")

    assert status.outcome is Outcome.PENDING
    assert "RPC down" in status.summary
    assert status.data["last_error"] == "RPC down"
