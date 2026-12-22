from pathlib import Path

from bloomset.store import LocalStore


def test_local_store_paths_under_root(tmp_path: Path) -> None:
    store = LocalStore(tmp_path)
    assert store.config_path == tmp_path / "config.json"
    for path in (store.train_dir, store.adapter_dir, store.samples_dir):
        assert path.parent == tmp_path
