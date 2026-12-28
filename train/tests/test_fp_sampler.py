from collections import Counter

import pytest

from temporal_model.train.fp_sampler import RotatingFpSampler

# 4 smoke, 7 false positives in 5 groups (group "a" has 3).
LABELS = [1] * 4 + [0] * 7
GROUPS = [None] * 4 + ["a", "a", "a", "b", "c", "d", "e"]


def _epochs(sampler: RotatingFpSampler, n: int) -> list[list[int]]:
    out = []
    for epoch in range(n):
        sampler.set_epoch(epoch)
        out.append(list(sampler))
    return out


def test_each_epoch_has_all_smoke_and_n_fp():
    sampler = RotatingFpSampler(LABELS, GROUPS, n_fp=2, seed=42)
    for epoch in _epochs(sampler, 10):
        assert len(epoch) == len(sampler) == 6
        assert sorted(i for i in epoch if i < 4) == [0, 1, 2, 3]


@pytest.mark.parametrize("n_fp", [2, 3, 4])
def test_no_artefact_twice_in_an_epoch_across_laps(n_fp: int):
    for seed in range(20):
        sampler = RotatingFpSampler(LABELS, GROUPS, n_fp=n_fp, seed=seed)
        for epoch in _epochs(sampler, 15):
            assert len({GROUPS[i] for i in epoch if i >= 4}) == n_fp


def test_all_groups_drawn_before_one_returns_and_members_rotate():
    sampler = RotatingFpSampler(LABELS, GROUPS, n_fp=5, seed=42)
    laps = _epochs(sampler, 3)
    for lap in laps:
        assert Counter(GROUPS[i] for i in lap if i >= 4) == Counter("abcde")
    assert {i for lap in laps for i in lap if i >= 4} == set(range(4, 11))


def test_reproducible_and_seed_dependent():
    make = lambda seed: RotatingFpSampler(LABELS, GROUPS, n_fp=2, seed=seed)  # noqa: E731
    assert _epochs(make(1), 5) == _epochs(make(1), 5) != _epochs(make(2), 5)


def test_rejects_ungrouped_fp_and_too_many_fp():
    with pytest.raises(ValueError, match="no group"):
        RotatingFpSampler([0], [None], n_fp=1, seed=0)
    with pytest.raises(ValueError, match="exceeds"):
        RotatingFpSampler(LABELS, GROUPS, n_fp=6, seed=0)
