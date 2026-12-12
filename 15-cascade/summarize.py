"""Recompute the working paper's table from the archived Harlequin release."""

import collections
import json
from pathlib import Path
import sys


def summarize(release):
    if release["rev"] != "9ed045a" or release["schema"] != 3:
        raise ValueError("Expected engine 9ed045a, release schema 3")
    targets = release["paper_evals"]["targets"]
    rows = []
    for method, name in [
        ("Cascade_vNext", "Cascade"),
        ("Plain_NUTS", "NUTS (position)"),
        ("Nutpie", "Internal NUTS (FisherGM)"),
    ]:
        counts = collections.Counter()
        complete = passed = references = entries = 0
        for target in targets:
            if method not in target["methods"]:
                continue
            entries += 1
            seeds = target["methods"][method]["seeds"]
            if sorted(seeds["seed"]) != [0, 1, 2]:
                raise ValueError(f"Unexpected seeds for {target['target']} and {method}")
            runs = list(zip(seeds["seed"], seeds["status"], seeds["max_rhat"],
                            seeds["divs"], seeds["mean_err"], strict=True))
            counts.update(status for _, status, *_ in runs)
            complete += all(status == "ok" for _, status, *_ in runs)
            passed += all(status == "ok" and rhat is not None and rhat <= 1.01 and divs == 0
                          for _, status, rhat, divs, _ in runs)
            references += any(err is not None for *_, err in runs)
        if set(counts) - {"ok", "incomplete", "timeout"} or not entries:
            raise ValueError(f"Check coverage and failure types for {method}")
        rows.append([name, entries, counts["ok"], counts["incomplete"], counts["timeout"],
                     complete, passed, references])
    return rows


if __name__ == "__main__":
    release = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(summarize(release), indent=2))
