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


def test_load_model_downloads_uncached_weights_as_its_own_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    monkeypatch.setattr(SanaModel, "is_cached", staticmethod(lambda _: False))
    monkeypatch.setattr(
        SanaModel, "download", staticmethod(lambda _: events.append("download"))
    )
    monkeypatch.setattr(
        SanaModel,
        "__init__",
        lambda self, hf_id, device: events.append("init"),
    )
    buffer = io.StringIO()
    reporter = Reporter(Console(file=buffer, force_terminal=False))
    load_model("sana-0.6b", "cpu", reporter)
    assert events == ["download", "init"]
    out = buffer.getvalue()
    assert out.index("download weights") < out.index("load model")
