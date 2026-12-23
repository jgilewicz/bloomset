from collections import Counter

import pytest

from experiments.beans.folds import Folds

LABELS = [0] * 100 + [1] * 100 + [2] * 100


def test_folds_are_stratified_disjoint_and_cover_everything() -> None:
    folds = Folds(LABELS, n_folds=5, seed=0)
    tests: list[int] = []
    for fold in range(5):
        train, test = folds.split(fold)
        assert not set(train) & set(test)
        assert Counter(LABELS[i] for i in test) == {0: 20, 1: 20, 2: 20}
        assert Counter(LABELS[i] for i in train) == {0: 80, 1: 80, 2: 80}
        tests += test
    assert sorted(tests) == list(range(300))


def test_folds_are_seeded_and_reject_bad_fold() -> None:
    assert Folds(LABELS, seed=1).split(0) == Folds(LABELS, seed=1).split(0)
    assert Folds(LABELS, seed=1).split(0) != Folds(LABELS, seed=2).split(0)
    with pytest.raises(ValueError, match="fold 5 out of range"):
        Folds(LABELS).split(5)
