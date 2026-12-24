from collections.abc import Generator

import diffusers.utils.logging as diffusers_logging
import huggingface_hub.utils as hub_utils
import huggingface_hub.utils.logging as hub_logging
import pytest
import transformers.utils.logging as transformers_logging


@pytest.fixture
def loud_hf() -> Generator[None, None, None]:
    loggers = (diffusers_logging, transformers_logging, hub_logging)
    levels = [logging.get_verbosity() for logging in loggers]
    bars = [
        logging.is_progress_bar_enabled()
        for logging in (diffusers_logging, transformers_logging)
    ]
    hub_disabled = hub_utils.are_progress_bars_disabled()
    for logging in loggers:
        logging.set_verbosity_info()
    diffusers_logging.enable_progress_bar()
    transformers_logging.enable_progress_bar()
    yield
    for logging, level in zip(loggers, levels, strict=True):
        logging.set_verbosity(level)
    for logging, enabled in zip(
        (diffusers_logging, transformers_logging), bars, strict=True
    ):
        if enabled:
            logging.enable_progress_bar()
        else:
            logging.disable_progress_bar()
    # transformers' bar switch also flips the hub flag, so restore it last
    if hub_disabled:
        hub_utils.disable_progress_bars()
    else:
        hub_utils.enable_progress_bars()
