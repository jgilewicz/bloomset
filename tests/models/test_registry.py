import io

import pytest
import torch
from rich.console import Console

from bloomset.constants import HF_ORG, VARIANTS
from bloomset.models import SanaModel, load_model
from bloomset.progress import Reporter


def test_variants_map_to_sana_512px_repos() -> None:
    assert VARIANTS == {
        "sana-1.6b": f"{HF_ORG}/Sana_1600M_512px_diffusers",
        "sana-0.6b": f"{HF_ORG}/Sana_600M_512px_diffusers",
    }


def test_load_model_unknown_name_lists_known_keys() -> None:
    with pytest.raises(ValueError, match="sana-0.6b.*sana-1.6b"):
        load_model("sana-xl")


@pytest.mark.skipif(torch.cuda.is_available(), reason="cuda present")
def test_unavailable_device_raises_with_hint() -> None:
    with pytest.raises(RuntimeError, match="device='cpu'"):
        load_model("sana-0.6b")


def _fake_sana(
    monkeypatch: pytest.MonkeyPatch, cached: str | None
) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(
        SanaModel, "cached_folder", staticmethod(lambda _: cached)
    )

    def _download(hf_id: str) -> str:
        events.append("download")
        return "/fresh"

    monkeypatch.setattr(SanaModel, "download", staticmethod(_download))
    monkeypatch.setattr(
        SanaModel,
        "__init__",
        lambda self, source, device: events.append(f"init {source}"),
    )
    return events


def _load_captured() -> str:
    buffer = io.StringIO()
    load_model("sana-0.6b", "cpu", Reporter(Console(file=buffer)))
    return buffer.getvalue()


def test_load_model_downloads_uncached_weights_as_its_own_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _fake_sana(monkeypatch, None)
    out = _load_captured()
    assert events == ["download", "init /fresh"]
    assert out.index("download weights") < out.index("load model")


def test_load_model_loads_cached_weights_from_the_local_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = _fake_sana(monkeypatch, "/cache/snap")
    out = _load_captured()
    assert events == ["init /cache/snap"]
    assert "download weights" not in out
