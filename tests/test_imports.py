from importlib import import_module

import pytest
from diffusers import SanaPipeline
from peft import LoraConfig

import bloomset


def test_version_is_set() -> None:
    assert bloomset.__version__.count(".") == 2


def test_sana_and_lora_classes_usable() -> None:
    assert issubclass(SanaPipeline, object)
    assert LoraConfig(r=4).r == 4


@pytest.mark.parametrize("module", ["accelerate", "safetensors", "torchvision"])
def test_other_runtime_deps_import(module: str) -> None:
    import_module(module)
