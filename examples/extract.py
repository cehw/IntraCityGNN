"""Regenerate the demo from Zenodo without making a network request."""

import argparse
from pathlib import Path

from intracity_gnn.data import write_demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_demo(args.source, args.output)
