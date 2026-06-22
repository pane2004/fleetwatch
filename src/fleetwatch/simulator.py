"""Fault-injecting cluster simulator.

THIS IS A SIMULATOR. It does not read real hardware. It generates realistic,
clearly-synthetic per-node telemetry for an AI-accelerator training cluster so
the whole FleetWatch pipeline (detect -> report -> export -> cordon) can run
end-to-end on a laptop with no GPUs.

A healthy fleet hovers around a baseline (high util, ~75-80GB used of 80,
~70-78C, clean ECC, ~400GB/s NVLink, tight step times). You can inject one of
four faults onto a chosen node:

  straggler  -> step_time on that node balloons (slow all-reduce participant)
  ecc        -> uncorrectable ECC errors appear (silent-data-corruption risk)
  thermal    -> temperature crosses throttle, clocks drop, throttle flag set
  nvlink     -> measured interconnect bandwidth collapses

The simulator is seedable for deterministic tests.
"""

from __future__ import annotations

import random
import time
from typing import List, Optional

from .telemetry import FleetSnapshot, NodeTelemetry

FAULTS = ("straggler", "ecc", "thermal", "nvlink")


class ClusterSimulator:
    """Generates successive `FleetSnapshot`s for a synthetic cluster.

    Parameters
    ----------
    n_nodes      number of nodes in the fleet
    seed         RNG seed for reproducible telemetry
    inject       optional fault name (see FAULTS)
    target       node id to inject onto; defaults to the middle node
    """

    def __init__(self, n_nodes: int = 8, seed: Optional[int] = None,
                 inject: Optional[str] = None, target: Optional[str] = None,
                 node_prefix: str = "gpu-node"):
        if inject is not None and inject not in FAULTS:
            raise ValueError(f"unknown fault '{inject}', choose from {FAULTS}")
        self.n_nodes = n_nodes
        self.rng = random.Random(seed)
        self.inject = inject
        self.node_prefix = node_prefix
        self.node_ids = [f"{node_prefix}-{i:02d}" for i in range(n_nodes)]
        self.target = target or self.node_ids[n_nodes // 2]
        if self.target not in self.node_ids:
            raise ValueError(f"target '{self.target}' not in fleet {self.node_ids}")

        # Cumulative ECC counters per node (monotonic, like real hardware).
        self._ecc_corr = {nid: 0 for nid in self.node_ids}
        self._ecc_uncorr = {nid: 0 for nid in self.node_ids}
        self._tick = 0

    # -- baseline healthy node ----------------------------------------------

    def _healthy_node(self, nid: str, ts: float) -> NodeTelemetry:
        r = self.rng
        # Slow accumulation of benign correctable ECC errors across the fleet.
        if r.random() < 0.10:
            self._ecc_corr[nid] += r.randint(1, 3)
        return NodeTelemetry(
            node_id=nid,
            ts=ts,
            gpu_util_pct=round(r.uniform(94.0, 99.5), 1),
            mem_used_gb=round(r.uniform(74.0, 79.0), 1),
            mem_total_gb=80.0,
            temp_c=round(r.uniform(68.0, 78.0), 1),
            power_w=round(r.uniform(580.0, 690.0), 1),
            sm_clock_mhz=round(r.uniform(1900.0, 1980.0), 0),
            ecc_correctable=self._ecc_corr[nid],
            ecc_uncorrectable=self._ecc_uncorr[nid],
            nvlink_gbps=round(r.uniform(385.0, 420.0), 1),
            step_time_ms=round(r.uniform(196.0, 204.0), 1),
            throttle_thermal=False,
        )

    # -- fault application ---------------------------------------------------

    def _apply_fault(self, n: NodeTelemetry) -> NodeTelemetry:
        if self.inject is None or n.node_id != self.target:
            return n
        r = self.rng
        if self.inject == "straggler":
            # 60-75% slower than the fleet: a clear synchronous-barrier stall.
            n.step_time_ms = round(n.step_time_ms * r.uniform(1.60, 1.75), 1)
            n.gpu_util_pct = round(r.uniform(80.0, 90.0), 1)  # stalls waiting
        elif self.inject == "ecc":
            # Uncorrectable errors accumulate -> silent-data-corruption risk.
            self._ecc_uncorr[n.node_id] += r.randint(1, 4)
            self._ecc_corr[n.node_id] += r.randint(40, 120)
            n.ecc_uncorrectable = self._ecc_uncorr[n.node_id]
            n.ecc_correctable = self._ecc_corr[n.node_id]
        elif self.inject == "thermal":
            n.temp_c = round(r.uniform(93.0, 98.0), 1)
            n.throttle_thermal = True
            n.sm_clock_mhz = round(r.uniform(1200.0, 1400.0), 0)  # clocks drop
            n.step_time_ms = round(n.step_time_ms * r.uniform(1.15, 1.30), 1)
        elif self.inject == "nvlink":
            # Interconnect bandwidth collapses to a small fraction.
            n.nvlink_gbps = round(r.uniform(90.0, 150.0), 1)
        return n

    # -- public API ----------------------------------------------------------

    def snapshot(self, ts: Optional[float] = None) -> FleetSnapshot:
        ts = ts if ts is not None else time.time()
        self._tick += 1
        nodes: List[NodeTelemetry] = []
        for nid in self.node_ids:
            node = self._healthy_node(nid, ts)
            node = self._apply_fault(node)
            nodes.append(node)
        return FleetSnapshot(ts=ts, nodes=nodes)
