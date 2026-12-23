"""Deterministic answer-order diagnostics on frozen test checkpoints."""

import copy


# Menguji dua urutan pilihan dan mengembalikan prediksi ke indeks jawaban aslinya.
def check_answer_order(rows, predict_rows, original_predictions):
    if not rows or len(rows) != len(original_predictions):
        raise ValueError("nonempty aligned rows and predictions required")
    results = {}
    for mode in ["rotate", "reverse"]:
        changed, mappings = [], []
        for row in rows:
            count = len(row["options"])
            order = (
                list(range(1, count)) + [0]
                if mode == "rotate"
                else list(reversed(range(count)))
            )
            item = copy.deepcopy(row)
            item["options"] = [row["options"][index] for index in order]
            item["target"] = order.index(row["target"])
            changed.append(item)
            mappings.append(order)
        predicted = predict_rows(changed)
        if len(predicted) != len(rows):
            raise ValueError("unaligned answer-order predictions")
        mapped = []
        for prediction, order in zip(predicted, mappings):
            index = prediction["prediction"]
            if type(index) is not int or not 0 <= index < len(order):
                raise ValueError("invalid answer-order prediction")
            mapped.append(order[index])
        results[mode] = dict(
            count=len(rows),
            accuracy=sum(value == row["target"] for value, row in zip(mapped, rows))
            / len(rows),
            agreement_with_original=sum(
                value == original["prediction"]
                for value, original in zip(mapped, original_predictions)
            )
            / len(rows),
            predictions=[
                dict(id=row["id"], original_answer_index=value)
                for row, value in zip(rows, mapped)
            ],
        )
    return dict(
        protocol="one cyclic shift and reverse; remap to original answer indices; not exhaustive",
        results=results,
    )
