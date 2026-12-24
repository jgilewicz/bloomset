import warnings

import diffusers.utils.logging as diffusers_logging
import huggingface_hub.utils as hub_utils
import huggingface_hub.utils.logging as hub_logging
import pytest
import transformers.utils.logging as transformers_logging

from bloomset.models.quiet import quiet_hf

pytestmark = pytest.mark.usefixtures("loud_hf")


def _state() -> tuple[object, ...]:
    return (
        diffusers_logging.get_verbosity(),
        diffusers_logging.is_progress_bar_enabled(),
        transformers_logging.get_verbosity(),
        transformers_logging.is_progress_bar_enabled(),
        hub_logging.get_verbosity(),
        hub_utils.are_progress_bars_disabled(),
    )


def test_quiet_hf_silences_inside_and_restores_after() -> None:
    before = _state()
    with quiet_hf():
        assert _state() == (
            diffusers_logging.ERROR,
            False,
            transformers_logging.ERROR,
            False,
            hub_logging.ERROR,
            True,
        )
    assert _state() == before


def test_quiet_hf_restores_after_an_exception() -> None:
    before = _state()
    with pytest.raises(RuntimeError, match="boom"):
        with quiet_hf():
            raise RuntimeError("boom")
    assert _state() == before


def test_nested_quiet_hf_stays_quiet_until_the_outer_exit() -> None:
    before = _state()
    with quiet_hf():
        quiet = _state()
        with quiet_hf():
            assert _state() == quiet
        assert _state() == quiet
    assert _state() == before


def test_quiet_hf_keeps_bars_the_caller_had_disabled() -> None:
    hub_utils.disable_progress_bars()
    with quiet_hf():
        pass
    assert hub_utils.are_progress_bars_disabled()


def _warn(message: str) -> None:
    warnings.warn(message, UserWarning, stacklevel=2)


def test_quiet_hf_hides_only_the_triton_fusion_warning() -> None:
    triton = "TRITON_DEFAULT_FP_FUSION is unset, set it"
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with quiet_hf():
            _warn(triton)
            _warn("something else")
        assert [str(w.message) for w in seen] == ["something else"]
        _warn(triton)
        assert len(seen) == 2
