"""Deterministic group-preserving samples for a small diagnostic pilot."""

from collections import defaultdict
import random
from .records import validate_records


# Memilih kelompok utuh dengan jumlah contoh tiap kelas yang mendekati seimbang.
def choose_groups(rows, limit, seed):
    validate_records(rows)
    if type(limit) is not int or limit < 1 or type(seed) is not int or seed < 0:
        raise ValueError("positive sample limit and nonnegative seed required")
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    labels = defaultdict(list)
    for key in sorted(groups):
        targets = {row["target"] for row in groups[key]}
        if len(targets) != 1:
            raise ValueError("pilot sampler requires one target per group")
        labels[next(iter(targets))].append(groups[key])
    if limit < len(labels):
        raise ValueError("limit must cover all classes")
    generator = random.Random(seed)
    result = []
    for index, target in enumerate(sorted(labels)):
        desired = limit // len(labels) + int(index < limit % len(labels))
        candidates = labels[target]
        generator.shuffle(candidates)
        selected = 0
        for group in candidates:
            if selected >= desired:
                break
            result.extend(group)
            selected += len(group)
    return sorted(result, key=lambda row: row["id"])
