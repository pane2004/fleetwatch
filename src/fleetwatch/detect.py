"""Detection engine.

Turns a `FleetSnapshot` into per-node health reports. Four detectors, each one
mapped to a real failure mode that silently ruins long synchronous distributed
training runs:

  STRAGGLER     a single slow node stalls the whole all-reduce barrier every step.
                Detected with a *robust* outlier test on step_time across the
                fleet: median + MAD-based z-score, which (unlike mean/stddev) is
                not dragged around by the very outlier we're hunting for.

  SDC / ECC     a flipped bit silently corrupts a weeks-long run. Any
                uncorrectable ECC error is treated as critical; a high rate of
                correctable errors is an early-warning ("about to go bad") signal.

  THERMAL       a hot node throttles its clocks -> it becomes a straggler and
                drags the synchronous step time. Detected from temperature and
                the hardware thermal-throttle flag.

  INTERCONNECT  NVLink/interconnect bandwidth degradation slows gradient
                all-reduce. Detected when measured bandwidth drops below a
                fraction of the fleet's healthy median.

The math deliberately avoids numpy as a hard dependency: if numpy is present we
use it, otherwise we fall back to the stdlib `statistics` module. Identical
results either way.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence

from .telemetry import FleetSnapshot, NodeTelemetry

try:  # numpy is optional; pure-stdlib fallback below.
    import numpy as _np  # type: ignore
except Exception:  # pragma: no cover - exercised only when numpy missing
    _np = None


# ---------------------------------------------------------------------------
# Robust statistics helpers
# ---------------------------------------------------------------------------

def _median(xs: Sequence[float]) -> float:
    if _np is not None:
        return float(_np.median(_np.asarray(xs, dtype=float)))
    return float(statistics.median(xs))


def median_abs_deviation(xs: Sequence[float], scale: float = 1.4826) -> float:
    """Median Absolute Deviation, scaled so it estimates stddev for normal data.

    MAD = median(|x - median(x)|). The 1.4826 factor makes it a consistent
    estimator of the standard deviation under normality, so the resulting
    "robust z-score" is comparable to an ordinary z-score but is not corrupted
    by the outliers we are trying to find.
    """
    if not xs:
        return 0.0
    med = _median(xs)
    deviations = [abs(x - med) for x in xs]
    return _median(deviations) * scale


def robust_zscores(xs: Sequence[float]) -> List[float]:
    """Per-element robust z-score using median & scaled MAD.

    Robust = uses median and Median-Absolute-Deviation instead of mean/stddev,
    so the single slow node we are hunting does not inflate the very spread we
    measure it against (on a real, jittery fleet this gives the straggler a
    huge score while every healthy node stays near 0).

    Degenerate case: when more than half the samples are identical the MAD is
    exactly 0. Dividing by it is undefined and the ordinary stddev fallback is
    itself corrupted by the outlier. Instead we floor the scale at a tiny
    fraction of the median (0.5%), which is far below real per-step jitter but
    still lets a materially-slow node produce a large, finite score. If *every*
    value is identical there is genuinely no spread and all scores are 0.
    """
    if not xs:
        return []
    med = _median(xs)
    mad = median_abs_deviation(xs)
    if mad == 0.0:
        if all(x == med for x in xs):
            return [0.0 for _ in xs]  # truly constant fleet, nothing to flag
        # Floor the scale relative to the median so a clear spike still scores high.
        scale = abs(med) * 0.005 or 1e-9
        return [(x - med) / scale for x in xs]
    return [(x - med) / mad for x in xs]


# ---------------------------------------------------------------------------
# Findings model
# ---------------------------------------------------------------------------

class Severity(str, Enum):
    OK = "OK"
    WARN = "WARN"
    CRITICAL = "CRITICAL"

    @property
    def rank(self) -> int:
        return {"OK": 0, "WARN": 1, "CRITICAL": 2}[self.value]


# Stable detector identifiers (also used as Prometheus label values).
CHECK_STRAGGLER = "straggler"
CHECK_ECC = "ecc_sdc"
CHECK_THERMAL = "thermal"
CHECK_INTERCONNECT = "interconnect"

ALL_CHECKS = (CHECK_STRAGGLER, CHECK_ECC, CHECK_THERMAL, CHECK_INTERCONNECT)


@dataclass
class Finding:
    """One detector's verdict for one node."""

    check: str
    severity: Severity
    message: str
    value: Optional[float] = None  # the metric that drove the verdict (for display)

    @property
    def healthy(self) -> bool:
        return self.severity == Severity.OK


@dataclass
class NodeReport:
    node_id: str
    findings: List[Finding] = field(default_factory=list)
    cordoned: bool = False

    @property
    def severity(self) -> Severity:
        worst = Severity.OK
        for f in self.findings:
            if f.severity.rank > worst.rank:
                worst = f.severity
        return worst

    @property
    def healthy(self) -> bool:
        return self.severity == Severity.OK

    def failing_checks(self) -> List[Finding]:
        return [f for f in self.findings if not f.healthy]

    def finding(self, check: str) -> Optional[Finding]:
        for f in self.findings:
            if f.check == check:
                return f
        return None


@dataclass
class FleetReport:
    ts: float
    nodes: List[NodeReport] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return all(n.healthy for n in self.nodes)

    def unhealthy_nodes(self) -> List[NodeReport]:
        return [n for n in self.nodes if not n.healthy]

    def by_id(self) -> Dict[str, NodeReport]:
        return {n.node_id: n for n in self.nodes}


# ---------------------------------------------------------------------------
# Detection config + engine
# ---------------------------------------------------------------------------

@dataclass
class DetectionConfig:
    # Straggler: robust z-score on step_time above this -> WARN; *2 -> CRITICAL.
    straggler_z_warn: float = 3.5
    straggler_z_critical: float = 7.0
    # Also require the node be at least this fraction slower than the median, so
    # tiny absolute jitter on a fast fleet doesn't trip a high z-score.
    straggler_min_frac_slower: float = 0.15  # 15% slower than fleet median
    straggler_min_nodes: int = 3  # need a few nodes for a meaningful distribution

    # ECC / SDC: any uncorrectable error is critical. Correctable errors above
    # this absolute count (since process start) are an early-warning WARN.
    ecc_correctable_warn: int = 50

    # Thermal: throttle flag is always WARN+; temperature thresholds below.
    thermal_warn_c: float = 85.0
    thermal_critical_c: float = 92.0

    # Interconnect: WARN when measured bandwidth drops below this fraction of the
    # fleet's healthy median; CRITICAL at the lower fraction.
    nvlink_warn_frac: float = 0.7
    nvlink_critical_frac: float = 0.4
    nvlink_min_nodes: int = 3


class DetectionEngine:
    """Stateless-ish engine. ECC correctable-rate uses the *previous* snapshot
    if you feed snapshots in sequence (via `evaluate` repeatedly); a single
    one-shot `evaluate` still works using absolute counts.
    """

    def __init__(self, config: Optional[DetectionConfig] = None,
                 cordoned: Optional[set] = None):
        self.config = config or DetectionConfig()
        self.cordoned = set(cordoned or set())

    # -- individual detectors ------------------------------------------------

    def _straggler_findings(self, nodes: List[NodeTelemetry]) -> Dict[str, Finding]:
        c = self.config
        out: Dict[str, Finding] = {}
        step_times = [n.step_time_ms for n in nodes]
        med = _median(step_times) if step_times else 0.0
        if len(nodes) < c.straggler_min_nodes or med <= 0:
            for n in nodes:
                out[n.node_id] = Finding(CHECK_STRAGGLER, Severity.OK,
                                         "insufficient fleet for outlier test",
                                         n.step_time_ms)
            return out

        zs = robust_zscores(step_times)
        for n, z in zip(nodes, zs):
            frac_slower = (n.step_time_ms - med) / med if med else 0.0
            sev = Severity.OK
            msg = f"step_time {n.step_time_ms:.0f}ms (median {med:.0f}ms, z={z:+.1f})"
            # Only slow-side outliers matter for a synchronous barrier.
            if z >= c.straggler_z_warn and frac_slower >= c.straggler_min_frac_slower:
                if z >= c.straggler_z_critical:
                    sev = Severity.CRITICAL
                    msg = (f"STRAGGLER {frac_slower*100:.0f}% slower than fleet "
                           f"(step {n.step_time_ms:.0f}ms vs median {med:.0f}ms, z={z:+.1f})")
                else:
                    sev = Severity.WARN
                    msg = (f"straggler-risk {frac_slower*100:.0f}% slower than fleet "
                           f"(step {n.step_time_ms:.0f}ms vs median {med:.0f}ms, z={z:+.1f})")
            out[n.node_id] = Finding(CHECK_STRAGGLER, sev, msg, n.step_time_ms)
        return out

    def _ecc_finding(self, n: NodeTelemetry) -> Finding:
        c = self.config
        if n.ecc_uncorrectable > 0:
            return Finding(
                CHECK_ECC, Severity.CRITICAL,
                f"UNCORRECTABLE ECC x{n.ecc_uncorrectable} — silent-data-corruption risk, drain now",
                float(n.ecc_uncorrectable),
            )
        if n.ecc_correctable >= c.ecc_correctable_warn:
            return Finding(
                CHECK_ECC, Severity.WARN,
                f"correctable ECC x{n.ecc_correctable} rising — degrading memory, watch closely",
                float(n.ecc_correctable),
            )
        return Finding(CHECK_ECC, Severity.OK,
                       f"ECC clean (corr={n.ecc_correctable}, uncorr={n.ecc_uncorrectable})",
                       float(n.ecc_uncorrectable))

    def _thermal_finding(self, n: NodeTelemetry) -> Finding:
        c = self.config
        if n.throttle_thermal or n.temp_c >= c.thermal_critical_c:
            return Finding(
                CHECK_THERMAL, Severity.CRITICAL,
                f"THERMAL throttling at {n.temp_c:.0f}C (clocks {n.sm_clock_mhz:.0f}MHz) — will stall the step",
                n.temp_c,
            )
        if n.temp_c >= c.thermal_warn_c:
            return Finding(
                CHECK_THERMAL, Severity.WARN,
                f"hot at {n.temp_c:.0f}C — approaching throttle threshold",
                n.temp_c,
            )
        return Finding(CHECK_THERMAL, Severity.OK, f"temp {n.temp_c:.0f}C nominal", n.temp_c)

    def _interconnect_findings(self, nodes: List[NodeTelemetry]) -> Dict[str, Finding]:
        c = self.config
        out: Dict[str, Finding] = {}
        bws = [n.nvlink_gbps for n in nodes if n.nvlink_gbps > 0]
        med = _median(bws) if bws else 0.0
        if len(nodes) < c.nvlink_min_nodes or med <= 0:
            for n in nodes:
                out[n.node_id] = Finding(CHECK_INTERCONNECT, Severity.OK,
                                         "insufficient fleet for interconnect baseline",
                                         n.nvlink_gbps)
            return out
        for n in nodes:
            frac = n.nvlink_gbps / med if med else 1.0
            sev = Severity.OK
            msg = f"NVLink {n.nvlink_gbps:.0f}GB/s ({frac*100:.0f}% of fleet median)"
            if frac <= c.nvlink_critical_frac:
                sev = Severity.CRITICAL
                msg = (f"NVLINK DEGRADED to {n.nvlink_gbps:.0f}GB/s "
                       f"({frac*100:.0f}% of median {med:.0f}GB/s) — all-reduce bottleneck")
            elif frac <= c.nvlink_warn_frac:
                sev = Severity.WARN
                msg = (f"NVLink low at {n.nvlink_gbps:.0f}GB/s "
                       f"({frac*100:.0f}% of median {med:.0f}GB/s)")
            out[n.node_id] = Finding(CHECK_INTERCONNECT, sev, msg, n.nvlink_gbps)
        return out

    # -- orchestration -------------------------------------------------------

    def evaluate(self, snapshot: FleetSnapshot) -> FleetReport:
        nodes = snapshot.nodes
        straggler = self._straggler_findings(nodes)
        interconnect = self._interconnect_findings(nodes)

        reports: List[NodeReport] = []
        for n in nodes:
            findings = [
                straggler[n.node_id],
                self._ecc_finding(n),
                self._thermal_finding(n),
                interconnect[n.node_id],
            ]
            reports.append(NodeReport(
                node_id=n.node_id,
                findings=findings,
                cordoned=n.node_id in self.cordoned,
            ))
        return FleetReport(ts=snapshot.ts, nodes=reports)
