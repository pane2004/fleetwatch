"""Telemetry data model.

A `NodeTelemetry` is one sample of one accelerator node's health counters,
modeled on what you'd actually scrape from DCGM / nvidia-smi / node_exporter
on a real GPU box. A `FleetSnapshot` is all nodes at one instant.

These are plain dataclasses with no behavior so they are trivial to serialize,
construct in tests, and feed from either the simulator or (in a real
deployment) a DCGM collector.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List


@dataclass
class NodeTelemetry:
    """One health sample for a single node (one accelerator / one rank slot).

    Fields mirror counters you would scrape from a real cluster:
      - gpu_util_pct / mem_used_gb / mem_total_gb : utilization
      - temp_c                                    : edge/junction temperature
      - power_w                                   : board power draw
      - sm_clock_mhz                              : current SM clock (drops when throttling)
      - ecc_correctable / ecc_uncorrectable       : *cumulative* ECC error counts
      - nvlink_gbps                               : measured NVLink/interconnect bandwidth
      - step_time_ms                              : last training step wall time (straggler signal)
      - throttle_thermal                          : hardware thermal-throttle flag (from DCGM clocks-throttle-reasons)
    """

    node_id: str
    ts: float  # unix epoch seconds

    gpu_util_pct: float = 0.0
    mem_used_gb: float = 0.0
    mem_total_gb: float = 80.0  # H100 80GB-class default

    temp_c: float = 0.0
    power_w: float = 0.0
    sm_clock_mhz: float = 0.0

    # ECC counters are cumulative (monotonic in real hardware); the detector
    # works on a rolling rate as well as absolute uncorrectable count.
    ecc_correctable: int = 0
    ecc_uncorrectable: int = 0

    nvlink_gbps: float = 0.0  # measured interconnect bandwidth this sample
    step_time_ms: float = 0.0  # last training step time (the straggler signal)

    throttle_thermal: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> "NodeTelemetry":
        return cls(**d)


@dataclass
class FleetSnapshot:
    """All node samples at one instant."""

    ts: float
    nodes: List[NodeTelemetry] = field(default_factory=list)

    def node_ids(self) -> List[str]:
        return [n.node_id for n in self.nodes]

    def by_id(self) -> Dict[str, NodeTelemetry]:
        return {n.node_id: n for n in self.nodes}
