import subprocess
import sys

import pytest

from bloomset.models import SanaSprintModel


def test_invalid_device_string_lists_valid_devices() -> None:
    with pytest.raises(ValueError, match="cpu"):
        SanaSprintModel("unused", device="tpu")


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
