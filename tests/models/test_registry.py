import pytest
import torch

from bloomset.constants import HF_ORG, VARIANTS
from bloomset.models import load_model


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
