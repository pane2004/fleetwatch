"""Tiny local state store for cordoned nodes.

`cordon` marks a node drained so the (simulated) scheduler stops placing
training ranks on it; `uncordon` reverses it. State is a small JSON file so it
survives across CLI invocations. In a real deployment this would be a call to
the cluster scheduler's API (Slurm `scontrol update`, Kubernetes
`kubectl cordon`, etc.); here it's a local file so the demo is self-contained.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Dict, Set

DEFAULT_STATE_PATH = os.environ.get(
    "FLEETWATCH_STATE", os.path.join(os.getcwd(), "fleetwatch_state.json")
)


@dataclass
class StateStore:
    path: str = DEFAULT_STATE_PATH

    def _load(self) -> Dict:
        if not os.path.exists(self.path):
            return {"cordoned": {}}
        try:
            with open(self.path, "r") as f:
                data = json.load(f)
            data.setdefault("cordoned", {})
            return data
        except (json.JSONDecodeError, OSError):
            return {"cordoned": {}}

    def _save(self, data: Dict) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        os.replace(tmp, self.path)

    def cordoned_nodes(self) -> Set[str]:
        return set(self._load()["cordoned"].keys())

    def cordon_info(self) -> Dict[str, Dict]:
        return dict(self._load()["cordoned"])

    def is_cordoned(self, node_id: str) -> bool:
        return node_id in self._load()["cordoned"]

    def cordon(self, node_id: str, reason: str = "") -> bool:
        """Returns True if a change was made (node was not already cordoned)."""
        data = self._load()
        if node_id in data["cordoned"]:
            return False
        data["cordoned"][node_id] = {"reason": reason, "ts": time.time()}
        self._save(data)
        return True

    def uncordon(self, node_id: str) -> bool:
        """Returns True if a change was made (node was cordoned)."""
        data = self._load()
        if node_id not in data["cordoned"]:
            return False
        del data["cordoned"][node_id]
        self._save(data)
        return True
