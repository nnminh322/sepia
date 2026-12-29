"""Read-only checks of the packaged SigRoute T5 data. Requires only Python 3.9+.

Run from any directory with python3 /path/to/check_prompts.py, or specify
the CL_Benchmark folder as the first positional argument. No model is loaded.
"""
import argparse
import hashlib
import json
from pathlib import Path


def render(benchmark, data, example):
    """Same pre-tokenization text as src/sigroute/data/cl_datasets.py."""
    definition = data["Definition"]
    has_definition = bool(definition)
    if isinstance(definition, list):
        definition = definition[0] if definition else ""
    definition = definition.strip()
    if benchmark == "SuperNI":
        template = (
            "Definition: " + definition
            + "\n\nNow complete the following example -\nInput: {0}\nOutput: "
        )
    elif benchmark == "Long_Sequence":
        template = (definition + "\n" if has_definition else "") + "{0}\nOutput: "
    else:
        raise ValueError(benchmark)
    return template.format(example["input"])


def key(prompt):
    return hashlib.sha256(prompt.partition("\n")[0].encode("utf-8")).digest()


def route(prompt, bank, fallback):
    # No dataset name, label, path, or separately supplied instruction field.
    return bank.get(key(prompt), fallback)


def check(root, benchmark):
    tasks = sorted(p.parent for p in (root / benchmark).glob("*/train.json"))
    if not tasks:
        raise FileNotFoundError(root / benchmark)
    bank = {}
    fallback = None
    for path in tasks:
        train = json.loads((path / "train.json").read_bytes())
        # The only task with no fixed instruction receives unmatched prompts.
        if not train["Definition"]:
            if fallback is not None:
                raise ValueError("Multiple tasks lack instructions")
            fallback = path.name
            continue
        keys = {key(render(benchmark, train, x)) for x in train["Instances"]}
        if len(keys) != 1:
            raise ValueError(f"{path.name}: expected a single stable first line")
        digest = keys.pop()
        if digest in bank:
            raise ValueError(f"Training prefix collision: {path.name}, {bank[digest]}")
        bank[digest] = path.name

    correct = total = duplicate = 0
    for path in tasks:
        raw = (path / "test.json").read_bytes()
        identical = (path / "dev.json").read_bytes() == raw
        duplicate += int(identical)
        test = json.loads(raw)
        prompts = (render(benchmark, test, x) for x in test["Instances"])
        hits = sum(route(prompt, bank, fallback) == path.name for prompt in prompts)
        n = len(test["Instances"])
        correct += hits
        total += n
        print(f"  {path.name}: {hits}/{n} correct, dev == test: {identical}")

    print(f"{benchmark}: {duplicate}/{len(tasks)} dev/test pairs byte-identical, "
          f"{len(bank)} stable first lines, {correct}/{total} correct task IDs, "
          f"fallback: {fallback or 'none'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[2] / "data" / "CL_Benchmark")
    args = parser.parse_args()
    for name in ("SuperNI", "Long_Sequence"):
        check(args.root, name)
