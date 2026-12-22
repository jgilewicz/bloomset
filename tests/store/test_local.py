from pathlib import Path

from bloomset.store import IArtifactStore, LocalStore


def test_local_store_paths_under_root(tmp_path: Path) -> None:
    store: IArtifactStore = LocalStore(tmp_path)
    assert store.config_path == tmp_path / "config.json"
    assert store.train_dir == tmp_path / "train"
    assert store.adapter_dir == tmp_path / "adapter"
    assert store.samples_dir == tmp_path / "samples"
    assert store.train_metadata_path == tmp_path / "train" / "metadata.jsonl"
    assert store.loss_log_path == tmp_path / "adapter" / "losses.jsonl"
    assert store.samples_metadata_path == (
        tmp_path / "samples" / "metadata.jsonl"
    )
    assert list(tmp_path.iterdir()) == []
