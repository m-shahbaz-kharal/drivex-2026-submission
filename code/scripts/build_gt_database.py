#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import TUMTrafDataset
from src.utils.geometry import CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-path", default="data_cache/gt_database.pkl")
    args = parser.parse_args()

    TUMTrafDataset.build_gt_database(
        dataset_root=args.dataset_root,
        output_path=args.output_path,
        classes=CLASSES,
    )


if __name__ == "__main__":
    main()
