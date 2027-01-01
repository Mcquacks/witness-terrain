"""Entry point for the lake-region terrain build.

Usage:
    python build_terrain.py --stage N

Each stage reads params.json, can be re-run on its own, and gives the same
result every time. See TERRAIN.md for what each stage does.
"""

import argparse
import sys

from terrain import stage1, stage2, stage3, stage4, stage5, stage6, stage7, stage8, stage9, stage10, stage11, stage12, stage13, stage14, stage15, stage16, stage17, stage18, stage19, stage20, stage21

STAGES = {
    1: stage1.run,
    2: stage2.run,
    3: stage3.run,
    4: stage4.run,
    5: stage5.run,
    6: stage6.run,
    7: stage7.run,
    8: stage8.run,
    9: stage9.run,
    10: stage10.run,
    11: stage11.run,
    12: stage12.run,
    13: stage13.run,
    14: stage14.run,
    15: stage15.run,
    16: stage16.run,
    17: stage17.run,
    18: stage18.run,
    19: stage19.run,
    20: stage20.run,
    21: stage21.run,
}


def main():
    parser = argparse.ArgumentParser(description="Build the lake-region terrain.")
    parser.add_argument("--stage", type=int, required=True, help="stage number to run")
    args = parser.parse_args()

    if args.stage not in STAGES:
        sys.exit(f"Stage {args.stage} is not built yet. Built stages: {sorted(STAGES)}")
    STAGES[args.stage]()


if __name__ == "__main__":
    main()
