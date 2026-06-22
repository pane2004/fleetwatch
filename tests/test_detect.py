"""Unit tests for the detection engine.

The core promise of FleetWatch: each injected fault trips exactly the right
detector on exactly the right node, and a clean fleet trips nothing.
"""

import pytest

from fleetwatch.detect import (
    CHECK_ECC,
    CHECK_INTERCONNECT,
    CHECK_STRAGGLER,
    CHECK_THERMAL,
    DetectionConfig,
    DetectionEngine,
    Severity,
    median_abs_deviation,
    robust_zscores,
)
from fleetwatch.simulator import ClusterSimulator
from fleetwatch.telemetry import FleetSnapshot, NodeTelemetry


def _engine():
    return DetectionEngine(DetectionConfig())


# ---------------------------------------------------------------------------
# Robust statistics
# ---------------------------------------------------------------------------

def test_mad_basic():
    # MAD of symmetric data: median is 3, abs devs [2,1,0,1,2] -> median 1 -> *1.4826
    assert median_abs_deviation([1, 2, 3, 4, 5]) == pytest.approx(1.4826, rel=1e-6)


def test_robust_zscore_flags_only_the_outlier():
    xs = [200, 201, 199, 200, 202, 198, 340]  # last is the outlier
    zs = robust_zscores(xs)
    assert zs[-1] > 5.0
    assert all(abs(z) < 3.5 for z in zs[:-1])


def test_robust_zscore_degenerate_all_equal():
    assert robust_zscores([200, 200, 200, 200]) == [0, 0, 0, 0]


# ---------------------------------------------------------------------------
# Detector-level tests with hand-built snapshots
# ---------------------------------------------------------------------------

def _healthy(nid, **over):
    base = dict(
        node_id=nid, ts=0.0, gpu_util_pct=97, mem_used_gb=76, temp_c=72,
        power_w=620, sm_clock_mhz=1950, ecc_correctable=0, ecc_uncorrectable=0,
        nvlink_gbps=400, step_time_ms=200, throttle_thermal=False)
    base.update(over)
    return NodeTelemetry(**base)


def _snap(nodes):
    return FleetSnapshot(ts=0.0, nodes=nodes)


def test_clean_fleet_is_healthy():
    snap = _snap([_healthy(f"n{i}") for i in range(8)])
    report = _engine().evaluate(snap)
    assert report.healthy
    assert report.unhealthy_nodes() == []


def test_straggler_flagged_on_exactly_one_node():
    nodes = [_healthy(f"n{i}") for i in range(8)]
    nodes[3].step_time_ms = 340  # 70% slower
    report = _engine().evaluate(_snap(nodes))
    by = report.by_id()
    assert by["n3"].finding(CHECK_STRAGGLER).severity != Severity.OK
    for i in range(8):
        if i == 3:
            continue
        assert by[f"n{i}"].finding(CHECK_STRAGGLER).severity == Severity.OK


def test_straggler_critical_when_very_slow():
    nodes = [_healthy(f"n{i}") for i in range(8)]
    nodes[2].step_time_ms = 600  # 3x
    report = _engine().evaluate(_snap(nodes))
    assert report.by_id()["n2"].finding(CHECK_STRAGGLER).severity == Severity.CRITICAL


def test_uncorrectable_ecc_is_critical():
    nodes = [_healthy(f"n{i}") for i in range(8)]
    nodes[5].ecc_uncorrectable = 1
    report = _engine().evaluate(_snap(nodes))
    f = report.by_id()["n5"].finding(CHECK_ECC)
    assert f.severity == Severity.CRITICAL
    assert "UNCORRECTABLE" in f.message


def test_correctable_ecc_storm_is_warn():
    nodes = [_healthy(f"n{i}") for i in range(8)]
    nodes[1].ecc_correctable = 200
    report = _engine().evaluate(_snap(nodes))
    assert report.by_id()["n1"].finding(CHECK_ECC).severity == Severity.WARN


def test_thermal_throttle_is_critical():
    nodes = [_healthy(f"n{i}") for i in range(8)]
    nodes[0].temp_c = 95
    nodes[0].throttle_thermal = True
    report = _engine().evaluate(_snap(nodes))
    assert report.by_id()["n0"].finding(CHECK_THERMAL).severity == Severity.CRITICAL


def test_thermal_warn_band():
    nodes = [_healthy(f"n{i}") for i in range(8)]
    nodes[0].temp_c = 87  # between warn(85) and critical(92)
    report = _engine().evaluate(_snap(nodes))
    assert report.by_id()["n0"].finding(CHECK_THERMAL).severity == Severity.WARN


def test_nvlink_degradation_flagged():
    nodes = [_healthy(f"n{i}") for i in range(8)]
    nodes[6].nvlink_gbps = 120  # 30% of 400
    report = _engine().evaluate(_snap(nodes))
    assert report.by_id()["n6"].finding(CHECK_INTERCONNECT).severity == Severity.CRITICAL


def test_node_severity_is_worst_of_checks():
    nodes = [_healthy(f"n{i}") for i in range(8)]
    nodes[0].temp_c = 87           # WARN thermal
    nodes[0].ecc_uncorrectable = 2  # CRITICAL ecc
    report = _engine().evaluate(_snap(nodes))
    assert report.by_id()["n0"].severity == Severity.CRITICAL


def test_small_fleet_does_not_false_positive_straggler():
    # Below straggler_min_nodes -> no distribution-based flag.
    nodes = [_healthy("a", step_time_ms=200), _healthy("b", step_time_ms=400)]
    report = _engine().evaluate(_snap(nodes))
    for nr in report.nodes:
        assert nr.finding(CHECK_STRAGGLER).severity == Severity.OK


# ---------------------------------------------------------------------------
# End-to-end through the simulator: injected fault -> right detector
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fault,check", [
    ("straggler", CHECK_STRAGGLER),
    ("ecc", CHECK_ECC),
    ("thermal", CHECK_THERMAL),
    ("nvlink", CHECK_INTERCONNECT),
])
def test_injected_fault_trips_expected_detector(fault, check):
    sim = ClusterSimulator(n_nodes=8, seed=7, inject=fault)
    target = sim.target
    report = _engine().evaluate(sim.snapshot())
    by = report.by_id()

    # The injected detector fires on the target node.
    assert by[target].finding(check).severity != Severity.OK, \
        f"{fault} did not trip {check} on {target}"

    # No *other* node is unhealthy (the fault is isolated to the target).
    for nid, nr in by.items():
        if nid == target:
            continue
        assert nr.healthy, f"unexpected fault on {nid} for injection={fault}: {nr.findings}"


def test_clean_simulator_fleet_is_healthy_over_many_ticks():
    sim = ClusterSimulator(n_nodes=8, seed=3, inject=None)
    eng = _engine()
    for _ in range(50):
        report = eng.evaluate(sim.snapshot())
        assert report.healthy, [n.failing_checks() for n in report.unhealthy_nodes()]


def test_cordon_marks_node_in_report():
    sim = ClusterSimulator(n_nodes=8, seed=1)
    eng = DetectionEngine(DetectionConfig(), cordoned={"gpu-node-02"})
    report = eng.evaluate(sim.snapshot())
    assert report.by_id()["gpu-node-02"].cordoned is True
    assert report.by_id()["gpu-node-01"].cordoned is False
