import subprocess
import sys

import pytest
import torch

from bloomset.models import VARIANTS, SanaSprintModel, load_model


def test_variants_map_to_sana_sprint_repos() -> None:
    hub = "Efficient-Large-Model"
    assert VARIANTS == {
        "sana-sprint-1.6b": f"{hub}/Sana_Sprint_1.6B_1024px_diffusers",
        "sana-sprint-0.6b": f"{hub}/Sana_Sprint_0.6B_1024px_diffusers",
    }


def test_load_model_unknown_name_lists_known_keys() -> None:
    with pytest.raises(ValueError, match="sana-sprint-0.6b.*sana-sprint-1.6b"):
        load_model("sana-xl")


def test_invalid_device_string_lists_valid_devices() -> None:
    with pytest.raises(ValueError, match="cpu"):
        SanaSprintModel("unused", device="tpu")


@pytest.mark.skipif(torch.cuda.is_available(), reason="cuda present")
def test_unavailable_device_raises_with_hint() -> None:
    with pytest.raises(RuntimeError, match="device='cpu'"):
        load_model("sana-sprint-0.6b")


def test_import_does_not_touch_network() -> None:
    code = (
        "import socket\n"
        "def deny(*a, **k): raise AssertionError('network used')\n"
        "socket.socket.connect = deny\n"
        "import bloomset.models\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
