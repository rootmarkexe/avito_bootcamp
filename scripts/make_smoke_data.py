import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.data.resolve() == args.out.resolve():
        parser.error("Use a separate output directory for the smoke dataset")
    args.out.mkdir(parents=True, exist_ok=True)

    for split_name, limit in (("train", 300), ("val", 100), ("test", 100)):
        source = args.data / f"{split_name}.csv"
        frame = pd.read_csv(source, dtype=str, keep_default_na=False)
        if len(frame) > limit:
            strata = frame.vertical
            if "target" in frame.columns:
                strata = strata + "_" + frame.target.ne("NONE").astype(str)
            frame, _ = train_test_split(
                frame, train_size=limit, stratify=strata, random_state=42
            )
            frame = frame.sort_index()
        frame.to_csv(args.out / source.name, index=False)
        print(split_name, len(frame))


if __name__ == "__main__":
    main()
