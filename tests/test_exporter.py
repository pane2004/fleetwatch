"""Tests for the Prometheus exporter output."""

from fleetwatch.detect import DetectionConfig, DetectionEngine
from fleetwatch.exporter import FleetExporter
from fleetwatch.simulator import ClusterSimulator


def test_exporter_emits_expected_metric_names():
    sim = ClusterSimulator(n_nodes=6, seed=4, inject="ecc")
    snap = sim.snapshot()
    report = DetectionEngine(DetectionConfig()).evaluate(snap)

    exp = FleetExporter()
    exp.update(snap, report)
    body = exp.render().decode()

    for name in [
        "fleetwatch_step_time_ms",
        "fleetwatch_temp_celsius",
        "fleetwatch_nvlink_gbps",
        "fleetwatch_ecc_uncorrectable_total",
        "fleetwatch_check_severity",
        "fleetwatch_node_severity",
        "fleetwatch_unhealthy_nodes",
        "fleetwatch_fleet_nodes",
    ]:
        assert name in body, f"missing metric {name}"

    # The injected ECC node should report a non-zero node severity gauge.
    target = sim.target
    assert f'fleetwatch_node_severity{{node="{target}"}} 2.0' in body


def test_exporter_reports_fleet_rollups():
    sim = ClusterSimulator(n_nodes=8, seed=11, inject="straggler")
    snap = sim.snapshot()
    report = DetectionEngine(DetectionConfig()).evaluate(snap)
    exp = FleetExporter()
    exp.update(snap, report)
    body = exp.render().decode()
    assert "fleetwatch_fleet_nodes 8.0" in body
    assert "fleetwatch_unhealthy_nodes 1.0" in body
