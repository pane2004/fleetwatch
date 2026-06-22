"""Tests for the cordon/uncordon local state store."""

from fleetwatch.state import StateStore


def test_cordon_uncordon_roundtrip(tmp_path):
    store = StateStore(path=str(tmp_path / "state.json"))
    assert store.cordoned_nodes() == set()

    assert store.cordon("gpu-node-03", reason="uncorrectable ECC") is True
    assert store.is_cordoned("gpu-node-03")
    assert store.cordoned_nodes() == {"gpu-node-03"}

    # Cordoning again is a no-op.
    assert store.cordon("gpu-node-03") is False

    assert store.uncordon("gpu-node-03") is True
    assert store.cordoned_nodes() == set()
    # Uncordoning an unknown node is a no-op.
    assert store.uncordon("gpu-node-03") is False


def test_state_persists_across_instances(tmp_path):
    path = str(tmp_path / "state.json")
    StateStore(path=path).cordon("n1", reason="thermal")
    reloaded = StateStore(path=path)
    assert "n1" in reloaded.cordoned_nodes()
    assert reloaded.cordon_info()["n1"]["reason"] == "thermal"


def test_corrupt_state_file_recovers(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{not valid json")
    store = StateStore(path=str(path))
    assert store.cordoned_nodes() == set()  # graceful fallback
