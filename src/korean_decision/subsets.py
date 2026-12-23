"""Nested, group-preserving training fractions for frozen-feature experiments."""

from collections import Counter, defaultdict
import math
import random
from .records import validate_records


# Membuat urutan grup yang mengikuti proporsi label tanpa memecah premise atau kalimat yang sama.
def group_order(rows, seed):
    validate_records(rows)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if any(row["split"] != "train" for row in rows):
        raise ValueError("subsets may only use training records")
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    totals = Counter(row["target"] for row in rows)
    generator = random.Random(seed)
    queues = {}
    for label in sorted(totals):
        keys = sorted(
            key
            for key, items in groups.items()
            if any(row["target"] == label for row in items)
        )
        generator.shuffle(keys)
        queues[label] = keys
    chosen = set()
    counts = Counter()
    number = 0
    result = []
    while len(chosen) < len(groups):
        for queue in queues.values():
            while queue and queue[-1] in chosen:
                queue.pop()
        available = [label for label, queue in queues.items() if queue]
        label = max(
            available,
            key=lambda value: (
                (number + 1) * totals[value] / len(rows) - counts[value],
                -value,
            ),
        )
        key = queues[label].pop()
        chosen.add(key)
        items = sorted(groups[key], key=lambda row: row["id"])
        result.append(items)
        counts.update(row["target"] for row in items)
        number += len(items)
    return result


# Memilih prefix grup yang bertingkat; jumlah aktual boleh sedikit melebihi target karena grup utuh.
def nested_subsets(rows, fractions, seed):
    if (
        not isinstance(fractions, list)
        or not fractions
        or any(
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not 0 < value <= 1
            for value in fractions
        )
        or fractions != sorted(set(fractions))
        or fractions[-1] != 1
    ):
        raise ValueError("fractions must be increasing, unique, and end at 1.0")
    ordered = group_order(rows, seed)
    all_labels = {row["target"] for row in rows}
    result = {}
    for fraction in fractions:
        target = math.ceil(len(rows) * fraction)
        selected = []
        present = set()
        for group in ordered:
            selected.extend(group)
            present.update(row["target"] for row in group)
            if len(selected) >= target and present == all_labels:
                break
        selected.sort(key=lambda row: row["id"])
        result[fraction] = selected
    return result


# Membuat nama folder yang tidak mencampur pecahan data berbeda.
def fraction_name(fraction):
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError("invalid fraction")
    return "fraction_" + format(fraction, ".8f").rstrip("0").rstrip(".").replace(
        ".", "p"
    )


# Mencatat ukuran dan label subset supaya persentase nominal tidak dianggap ukuran yang persis.
def subset_info(rows, total):
    return dict(
        examples=len(rows),
        actual_training_fraction=len(rows) / total,
        groups=len({row["group_id"] for row in rows}),
        label_counts={
            str(key): value
            for key, value in sorted(Counter(row["target"] for row in rows).items())
        },
    )
