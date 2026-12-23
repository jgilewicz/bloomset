from bloomset.constants import VARIANTS
from bloomset.models.base import IBaseModel
from bloomset.models.sana import SanaModel


def load_model(name: str, device: str = "cuda") -> IBaseModel:
    if name not in VARIANTS:
        raise ValueError(
            f"unknown model {name!r}, known models: {sorted(VARIANTS)}"
        )
    return SanaModel(VARIANTS[name], device)
