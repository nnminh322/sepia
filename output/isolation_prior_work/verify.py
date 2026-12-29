"""Recompute two matched MNLI-vs-backbone differences from O4 predictions. No training."""
import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "o4_sequential"
SEEDS = ("7", "27", "47")
FIELDS = ("fixed", "base_fixed", "linear", "base_linear")


def read(name):
    with (SRC / name).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def main():
    matrix = defaultdict(lambda: defaultdict(dict))
    for row in read("predictions.csv"):
        if row["task"] == "mnli":
            continue
        records = matrix[row["task"]][row["seed"]]
        key = row["index"], row["group"], row["gold"]
        assert key not in records
        records[key] = [int(row[f] == row["gold"]) for f in FIELDS]
    assert len(matrix) == 14
    reference = {(r["task"], r["seed"]): r for r in read("by_seed.csv")}
    intervals = {(r["scope"], r["method"], r["reference"]): r for r in read("contrasts.csv")}
    result = []
    for task, by_seed in matrix.items():
        assert set(by_seed) == set(SEEDS)
        n = len(by_seed[SEEDS[0]])
        scores = []
        for seed in SEEDS:
            assert by_seed[seed].keys() == by_seed[SEEDS[0]].keys()
            ref = reference[task, seed]
            assert n == int(ref["n"])
            values = [100 * mean(x) for x in zip(*by_seed[seed].values())]
            for field, val in zip(FIELDS, values):
                assert abs(val - float(ref[field])) < 1e-8
            scores.append(values)
        result.append((task, n, list(map(mean, zip(*scores)))))
    result.append(("after_mnli", sum(r[1] for r in result), list(map(mean, zip(*(r[2] for r in result))))))
    with (HERE / "o4.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "n_eval", "mnli_forced", "base_forced", "mnli_linear", "base_linear",
                         "delta_forced", "forced_lo", "forced_hi", "delta_linear", "linear_lo", "linear_hi"])
        for task, n, values in result:
            output = list(values)
            for i in (0, 2):
                diff = values[i] - values[i+1]
                ref = intervals[task, FIELDS[i], FIELDS[i+1]]
                assert abs(diff - float(ref["delta"])) < 1e-8
                # Reuse original paired intervals. These are separate, not CIs on their difference.
                output += [diff, float(ref["lo"]), float(ref["hi"])]
            writer.writerow([task, n, *(f"{x:.4f}" for x in output)])
            print(f"{task:12s} {n:4d}  {output[4]:+6.2f}  {output[7]:+6.2f}")


if __name__ == "__main__":
    main()
