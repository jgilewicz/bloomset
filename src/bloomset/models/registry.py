from bloomset.constants import VARIANTS
from bloomset.models.base import IBaseModel
from bloomset.models.sana_sprint import SanaSprintModel


def load_model(name: str, device: str = "cuda") -> IBaseModel:
    if name not in VARIANTS:
        raise ValueError(
            f"unknown model {name!r}, known models: {sorted(VARIANTS)}"
        )
    return SanaSprintModel(VARIANTS[name], device)
