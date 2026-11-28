"""Rebuild deployment/target_support.json.

Maps a SHA-1 prefix of each protein sequence in BindingDB_Kd to the number of
distinct drug pairs the dataset holds for that target. The interface uses the
count to choose which row of results/rmse_by_target_size.csv describes the
expected error for a query target, so its confidence interval reflects how well
represented that target is.

Only hashes and counts are stored, so no sequence data is redistributed.

Usage:  python deployment/build_target_support.py
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUTPUT = pathlib.Path(__file__).resolve().parent / "target_support.json"


def main() -> None:
    from src.data import get_full_df

    frame = get_full_df()
    pairs = frame.drop_duplicates(subset=["Drug", "Target"])
    counts = pairs.groupby("Target").size()
    support = {
        hashlib.sha1(str(sequence).encode()).hexdigest()[:16]: int(count)
        for sequence, count in counts.items()
    }
    OUTPUT.write_text(json.dumps(support))
    print(f"{len(support):,} targets written to {OUTPUT}")


if __name__ == "__main__":
    main()
