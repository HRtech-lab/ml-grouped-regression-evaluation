"""Write deterministic paired predictions with unequal group sizes."""

import csv
import sys
from pathlib import Path


def generate(output: Path) -> None:
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("sample_id", "group_id", "fold", "target", "baseline", "candidate"))
        for group in range(24):
            large = group % 4 == 0
            count = 32 if large else 4
            for index in range(count):
                target = 60 + group + index / 4
                direction = 1 if index % 2 == 0 else -1
                jitter = (group % 3) / 4
                baseline = target + direction * ((1 if large else 3) + jitter)
                candidate = target + direction * ((3 if large else 1) + jitter)
                writer.writerow(
                    (
                        f"{group:02d}-{index:02d}",
                        f"group-{group:02d}",
                        f"fold-{group // 4}",
                        target,
                        baseline,
                        candidate,
                    )
                )


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
