import json
import shutil
from pathlib import Path

import pytest
import torch
from PIL import Image

from bloomset import Bloomset
from bloomset.constants import VARIANTS
from bloomset.store import LocalStore

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_full_pipeline_e2e(tmp_path: Path, variant: str) -> None:
    src = tmp_path / "src"
    for cls, color in (("rose", "red"), ("tulip", "yellow")):
        (src / cls).mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (64, 64), color).save(src / cls / f"{i}.png")
    out = tmp_path / variant
    try:
        fitted = Bloomset(variant, out, "cuda", steps=2, resolution=512)
        fitted.fit(src)
        assert len(fitted.augment(1)) == 6
        shutil.rmtree(LocalStore(out).samples_dir)
        ds = Bloomset(model=variant, output_dir=out, device="cuda").augment(2)
        store = LocalStore(out)
        assert store.config_path.is_file()
        assert len(store.loss_log_path.read_text().splitlines()) == 2
        assert len(ds) == 8 and len(ds.synthetic_subset()) == 4
        assert ds.synthetic_subset()[0][0].size == (512, 512)
    finally:
        torch.cuda.empty_cache()


def test_reproducible_metadata(tmp_path: Path) -> None:
    src = tmp_path / "src"
    for cls, color in (("rose", "red"), ("tulip", "yellow")):
        (src / cls).mkdir(parents=True)
        for i in range(4):
            Image.new("RGB", (64, 64), color).save(src / cls / f"{i}.png")

    def _run(name: str) -> list[dict[str, object]]:
        out = tmp_path / name
        bs = Bloomset(
            "sana-sprint-0.6b",
            out,
            "cuda",
            steps=2,
            resolution=512,
            seed=42,
        )
        bs.run(src, per_class=2)
        lines = (
            LocalStore(out)
            .samples_metadata_path.read_text(encoding="utf-8")
            .splitlines()
        )
        return [
            {k: v for k, v in json.loads(line).items() if k != "adapter"}
            for line in lines
        ]

    try:
        first = _run("run_a")
        second = _run("run_b")
        assert first and first == second
    finally:
        torch.cuda.empty_cache()
