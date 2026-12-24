import re
import warnings
from collections.abc import Generator
from contextlib import ExitStack, contextmanager

import diffusers.utils.logging as diffusers_logging
import huggingface_hub.utils as hub_utils
import huggingface_hub.utils.logging as hub_logging
import transformers.utils.logging as transformers_logging

from bloomset.constants import TRITON_FUSION_WARNING


@contextmanager
def quiet_hf() -> Generator[None, None, None]:
    with ExitStack() as stack:
        stack.enter_context(warnings.catch_warnings())
        warnings.filterwarnings(
            "ignore",
            message=re.escape(TRITON_FUSION_WARNING),
            category=UserWarning,
        )
        # registered first so it restores last: transformers' bar switch also
        # flips the hub's global flag
        stack.callback(
            hub_utils.disable_progress_bars
            if hub_utils.are_progress_bars_disabled()
            else hub_utils.enable_progress_bars
        )
        for logging in (diffusers_logging, transformers_logging):
            stack.callback(logging.set_verbosity, logging.get_verbosity())
            if logging.is_progress_bar_enabled():
                stack.callback(logging.enable_progress_bar)
            logging.set_verbosity_error()
            logging.disable_progress_bar()
        stack.callback(hub_logging.set_verbosity, hub_logging.get_verbosity())
        hub_logging.set_verbosity_error()
        hub_utils.disable_progress_bars()
        yield
