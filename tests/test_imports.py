from importlib.metadata import version

import safetensors
from diffusers import SanaPipeline
from peft import LoraConfig

import bloomset


def test_version_matches_package_metadata() -> None:
    assert bloomset.__version__ == version("bloomset")


def test_sana_lora_stack_imports() -> None:
    assert SanaPipeline.__name__ == "SanaPipeline"
    assert LoraConfig(r=4).r == 4
    assert safetensors.__version__
