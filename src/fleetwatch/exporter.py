"""Prometheus exporter.

Translates each `FleetReport` (and the raw telemetry behind it) into Prometheus
metrics on a `/metrics` endpoint, so a real Prometheus can scrape FleetWatch and
Grafana can chart/alert on the fleet. Gauges are keyed by node so you get
per-node time series; the per-check health gauge (0=OK,1=WARN,2=CRITICAL) is the
backbone of alerting.

We use a `CollectorRegistry` we own (not the global default) so the exporter is
testable and embeddable.
"""

from __future__ import annotations

from typing import Optional

from prometheus_client import CollectorRegistry, Gauge, generate_latest, start_http_server

from .detect import ALL_CHECKS, FleetReport
from .telemetry import FleetSnapshot


class FleetExporter:
    def __init__(self, registry: Optional[CollectorRegistry] = None):
        self.registry = registry or CollectorRegistry()

        # Raw telemetry gauges (per node).
        self.g_step_time = Gauge(
            "fleetwatch_step_time_ms", "Last training step time (ms)",
            ["node"], registry=self.registry)
        self.g_temp = Gauge(
            "fleetwatch_temp_celsius", "GPU temperature (C)",
            ["node"], registry=self.registry)
        self.g_util = Gauge(
            "fleetwatch_gpu_util_percent", "GPU utilization (%)",
            ["node"], registry=self.registry)
        self.g_nvlink = Gauge(
            "fleetwatch_nvlink_gbps", "Measured NVLink/interconnect bandwidth (GB/s)",
            ["node"], registry=self.registry)
        self.g_ecc_corr = Gauge(
            "fleetwatch_ecc_correctable_total", "Cumulative correctable ECC errors",
            ["node"], registry=self.registry)
        self.g_ecc_uncorr = Gauge(
            "fleetwatch_ecc_uncorrectable_total", "Cumulative uncorrectable ECC errors",
            ["node"], registry=self.registry)

        # Health gauges. 0=OK, 1=WARN, 2=CRITICAL.
        self.g_check_health = Gauge(
            "fleetwatch_check_severity",
            "Detector severity (0=OK,1=WARN,2=CRITICAL)",
            ["node", "check"], registry=self.registry)
        self.g_node_health = Gauge(
            "fleetwatch_node_severity",
            "Worst-of-checks node severity (0=OK,1=WARN,2=CRITICAL)",
            ["node"], registry=self.registry)
        self.g_cordoned = Gauge(
            "fleetwatch_node_cordoned",
            "1 if node is cordoned/drained, else 0",
            ["node"], registry=self.registry)

        # Fleet-level rollups.
        self.g_unhealthy = Gauge(
            "fleetwatch_unhealthy_nodes",
            "Number of nodes with at least one non-OK check",
            registry=self.registry)
        self.g_fleet_size = Gauge(
            "fleetwatch_fleet_nodes", "Number of nodes observed",
            registry=self.registry)

    def update(self, snapshot: FleetSnapshot, report: FleetReport) -> None:
        tele = snapshot.by_id()
        for nr in report.nodes:
            t = tele.get(nr.node_id)
            if t is not None:
                self.g_step_time.labels(nr.node_id).set(t.step_time_ms)
                self.g_temp.labels(nr.node_id).set(t.temp_c)
                self.g_util.labels(nr.node_id).set(t.gpu_util_pct)
                self.g_nvlink.labels(nr.node_id).set(t.nvlink_gbps)
                self.g_ecc_corr.labels(nr.node_id).set(t.ecc_correctable)
                self.g_ecc_uncorr.labels(nr.node_id).set(t.ecc_uncorrectable)

            for f in nr.findings:
                self.g_check_health.labels(nr.node_id, f.check).set(f.severity.rank)
            # Ensure every check label exists even if a detector returned nothing.
            present = {f.check for f in nr.findings}
            for check in ALL_CHECKS:
                if check not in present:
                    self.g_check_health.labels(nr.node_id, check).set(0)

            self.g_node_health.labels(nr.node_id).set(nr.severity.rank)
            self.g_cordoned.labels(nr.node_id).set(1 if nr.cordoned else 0)

        self.g_unhealthy.set(len(report.unhealthy_nodes()))
        self.g_fleet_size.set(len(report.nodes))

    def render(self) -> bytes:
        """Return the current /metrics body (used by tests and the CLI)."""
        return generate_latest(self.registry)

    def start_http(self, port: int, addr: str = "0.0.0.0"):
        """Start a background HTTP server exposing /metrics. Returns the server."""
        server, thread = start_http_server(port, addr=addr, registry=self.registry)
        return server
