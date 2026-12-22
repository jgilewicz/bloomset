from importlib.metadata import version

from bloomset.bloomset import Bloomset
from bloomset.dataset import AugmentedDataset

__version__ = version("bloomset")
__all__ = ["AugmentedDataset", "Bloomset", "__version__"]
