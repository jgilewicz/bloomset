import torch

from bloomset.constants import SUPPORTED_DEVICES


def device_available(kind: str) -> bool:
    if kind == "cuda":
        return torch.cuda.is_available()
    if kind == "mps":
        return torch.backends.mps.is_available()
    return True


def resolve_device(device: str) -> torch.device:
    kind = device.split(":", 1)[0]
    if kind not in SUPPORTED_DEVICES:
        raise ValueError(
            f"unsupported device {device!r}, use one of "
            f"{sorted(SUPPORTED_DEVICES)}"
        )
    if not device_available(kind):
        raise RuntimeError(
            f"device {device!r} is not available on this machine, "
            "pass device='cpu' (slow) or run on a machine with it"
        )
    return torch.device(device)
