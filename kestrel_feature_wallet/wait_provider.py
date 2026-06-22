"""
Wait provider for blockchain transaction confirmation.

Integrates sent transactions with Kestrel Sovereign's unified wait system so
that ``wait("tx:<network>:<tx_hash>")`` blocks until the transaction reaches a
terminal state, and ``wait(..., mode="signal")`` registers a watch the host
reconciler drives.

This case is intentionally simpler than the visual/LoRA waitables: confirmation
polling is **read-only**. The provider only reads a transaction receipt and
classifies it — there is no side-effectful finalization, no billing cleanup,
and therefore no idempotency hazard. A poll can be retried freely.

The provider is **poll-only**: the wallet feature keeps no durable registry of
in-flight transactions, so it does not implement ``active_handles`` (the
``MonitorableWaitable`` extension). Both blocking ``wait`` and ``mode="signal"``
work — the reconciler simply cannot enumerate handles the agent never blocked
on, which matches the wallet's stateless tool model.

The contract (``Waitable``/``WaitStatus``/``Outcome``) ships from the SDK, so
this module never imports kestrel-sovereign core — core must not be a dependency
of a feature.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar, Optional, Tuple

from kestrel_sdk.tools.waitable import Outcome, WaitStatus

logger = logging.getLogger(__name__)


class TxWaitable:
    """Teach the wait engine about ``tx:`` handles.

    Handle format: ``"<network>:<tx_hash>"`` — e.g.
    ``"ethereum_sepolia:0xabc...def"``. The engine strips the leading
    ``"tx:"`` kind prefix before calling :meth:`poll`, so the value passed
    here is ``"<network>:<tx_hash>"``. We split on the **first** ``:`` only:
    the network name has no colons, and an EVM tx hash (``0x`` + hex) has none
    either, but splitting on the first colon keeps us robust regardless.
    """

    kind: ClassVar[str] = "tx"
    # No signal-resume path: the wallet keeps no durable in-flight registry,
    # so there is nothing for a reconciler to emit a completion signal from
    # beyond an explicit blocking wait. Poll-only.
    signal: ClassVar[Optional[str]] = None

    def __init__(self, feature: Any):
        self._feature = feature

    @staticmethod
    def _parse(handle: str) -> Tuple[str, str]:
        """Split a ``"<network>:<tx_hash>"`` handle into its parts.

        Splits on the first ``:`` only. Raises ``ValueError`` if either part
        is missing.
        """
        network, sep, tx_hash = handle.partition(":")
        if not sep or not network or not tx_hash:
            raise ValueError(
                f"tx wait handle must be '<network>:<tx_hash>', got {handle!r}"
            )
        return network, tx_hash

    async def poll(self, handle: str) -> WaitStatus:
        """Read and classify one observation of a transaction's status."""
        try:
            network, tx_hash = self._parse(handle)
        except ValueError as exc:
            return WaitStatus(
                Outcome.FAILED,
                str(exc),
                data={"handle": handle},
            )

        data = {"network": network, "tx_hash": tx_hash}

        adapter = self._feature.get_chain_adapter(network)
        if adapter is None:
            return WaitStatus(
                Outcome.FAILED,
                f"no adapter for network {network}",
                data=data,
            )

        try:
            result = await adapter.get_transaction_status(tx_hash)
        except Exception as exc:  # transient RPC/connection error
            # codex P2: a read failure is NOT a transaction failure. FAILED is
            # terminal to the wait engine and would abandon a tx that may still
            # confirm. Stay PENDING so the next poll retries; only a mined
            # reverted receipt (status == 0, handled below) is a real FAILED.
            logger.warning("tx status poll failed for %s (will retry): %s", handle, exc)
            return WaitStatus(
                Outcome.PENDING,
                f"tx {tx_hash} on {network}: status read failed, retrying ({exc})",
                data={**data, "last_error": str(exc)},
            )

        if result is None:
            # Convention: None == still pending (not yet mined).
            return WaitStatus(
                Outcome.PENDING,
                f"tx {tx_hash} on {network} pending confirmation",
                data=data,
            )

        data.update(
            {
                "block_number": result.block_number,
                "gas_used": result.gas_used,
                "error": result.error,
            }
        )

        if result.success:
            return WaitStatus(
                Outcome.DONE,
                f"tx {tx_hash} confirmed on {network} "
                f"(block {result.block_number})",
                data=data,
            )

        return WaitStatus(
            Outcome.FAILED,
            f"tx {tx_hash} failed on {network}: {result.error or 'reverted'}",
            data=data,
        )
