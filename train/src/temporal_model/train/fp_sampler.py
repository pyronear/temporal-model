"""Epoch sampler drawing new false positives at each epoch, one per artefact.

Each epoch holds every smoke tube once and ``n_fp`` false positives, so the
class balance and the number of steps do not depend on the size of the pool.
The false positives walk through shuffled lists of artefact groups: every group
is drawn before one comes back, and a group with several tubes shows another
one each time.
"""

from collections import defaultdict
from collections.abc import Iterator

import numpy as np
from torch.utils.data import Sampler


class RotatingFpSampler(Sampler[int]):
    """Indices for one epoch, a pure function of ``(seed, epoch)``.

    Args:
        labels: 1 (smoke) or 0 (false positive) per dataset index.
        groups: Artefact group per dataset index (ignored for smoke).
        n_fp: False positives per epoch.
        seed: Run seed.
    """

    def __init__(
        self, labels: list[int], groups: list[str | None], n_fp: int, seed: int
    ) -> None:
        self.smoke = [i for i, label in enumerate(labels) if label == 1]
        by_group: dict[str, list[int]] = defaultdict(list)
        for i, (label, group) in enumerate(zip(labels, groups, strict=True)):
            if label != 1:
                if group is None:
                    raise ValueError(f"false positive at index {i} has no group")
                by_group[group].append(i)
        rng = np.random.default_rng(seed)
        self.members = [rng.permutation(by_group[g]) for g in sorted(by_group)]
        if n_fp > len(self.members):
            raise ValueError(f"n_fp={n_fp} exceeds the {len(self.members)} groups")
        self.n_fp = n_fp
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Called by Lightning at the start of each training epoch."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.smoke) + self.n_fp

    def _fp(self, position: int, orders: dict[int, np.ndarray]) -> int:
        """The false positive at ``position`` of the endless walk over groups."""
        lap, slot = divmod(position, len(self.members))
        if lap not in orders:
            orders[lap] = np.random.default_rng([self.seed, 0, lap]).permutation(
                len(self.members)
            )
        tubes = self.members[orders[lap][slot]]
        return int(tubes[lap % len(tubes)])

    def __iter__(self) -> Iterator[int]:
        orders: dict[int, np.ndarray] = {}
        start = self.epoch * self.n_fp
        fps = [self._fp(p, orders) for p in range(start, start + self.n_fp)]
        rng = np.random.default_rng([self.seed, 1, self.epoch])
        return iter(rng.permutation(self.smoke + fps).tolist())
