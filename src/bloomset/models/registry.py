from bloomset.constants import STAGE_DOWNLOAD, STAGE_LOAD, VARIANTS
from bloomset.models.base import IBaseModel
from bloomset.models.sana import SanaModel
from bloomset.models.utils import resolve_device
from bloomset.progress import Reporter


def load_model(
    name: str, device: str = "cuda", reporter: Reporter | None = None
) -> IBaseModel:
    if name not in VARIANTS:
        raise ValueError(
            f"unknown model {name!r}, known models: {sorted(VARIANTS)}"
        )
    resolve_device(device)
    reporter = reporter or Reporter()
    hf_id = VARIANTS[name]
    folder = SanaModel.cached_folder(hf_id)
    if folder is None:
        with reporter.stage(STAGE_DOWNLOAD, hf_id):
            folder = SanaModel.download(hf_id)
    with reporter.stage(STAGE_LOAD, f"{name} on {device}"):
        return SanaModel(folder, device)
