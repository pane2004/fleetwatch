"""FleetWatch — fleet health monitoring for AI-accelerator training clusters.

Catches the silent killers of long synchronous distributed-training runs:
stragglers, ECC / silent-data-corruption signals, thermal throttling, and
interconnect (NVLink) degradation. Exposes everything as Prometheus metrics
and can cordon an unhealthy node so the scheduler stops placing ranks on it.
"""

from .telemetry import NodeTelemetry, FleetSnapshot
from .detect import (
    DetectionEngine,
    DetectionConfig,
    Severity,
    Finding,
    NodeReport,
)

__version__ = "0.1.0"

__all__ = [
    "NodeTelemetry",
    "FleetSnapshot",
    "DetectionEngine",
    "DetectionConfig",
    "Severity",
    "Finding",
    "NodeReport",
    "__version__",
]
