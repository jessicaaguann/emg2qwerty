import argparse
import csv
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)


def main():
    parser = argparse.ArgumentParser(
        description="Export TensorBoard scalar metrics from experiment runs."
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Experiment name and run directory. Repeat for each run.",
    )
    parser.add_argument(
        "--output",
        default="training_metrics.csv",
        help="Output CSV path.",
    )
    args = parser.parse_args()

    runs = {}

    for item in args.run:
        name, separator, path = item.partition("=")

        if not separator or not name.strip() or not path.strip():
            parser.error(f"Invalid run specification: {item}")

        if name in runs:
            parser.error(f"Duplicate experiment name: {name}")

        root = Path(path).expanduser().resolve()

        if not root.is_dir():
            raise FileNotFoundError(root)

        runs[name] = root

    rows = []

    for name, root in runs.items():
        print(f"\n===== {name} =====")

        event_files = sorted(root.rglob("events.out.tfevents*"))

        if not event_files:
            raise FileNotFoundError(
                f"No TensorBoard event files found in {root}"
            )

        events = {}

        for path in event_files:
            ea = EventAccumulator(
                str(path),
                size_guidance={"scalars": 0},
            )
            ea.Reload()

            for tag in ea.Tags().get("scalars", []):
                for event in ea.Scalars(tag):
                    key = (tag, event.step)

                    if (
                        key not in events
                        or event.wall_time > events[key].wall_time
                    ):
                        events[key] = event

        if not events:
            raise ValueError(f"No scalar metrics found in {root}")

        for (tag, step), event in sorted(events.items()):
            rows.append({
                "experiment": name,
                "metric": tag,
                "step": step,
                "value": event.value,
                "wall_time": event.wall_time,
            })

        for tag in sorted({key[0] for key in events}):
            values = [
                event for (t, _), event in events.items()
                if t == tag
            ]

            print(
                f"{tag}: {len(values)} observations, "
                f"min={min(e.value for e in values):.4f}, "
                f"max={max(e.value for e in values):.4f}"
            )

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment",
                "metric",
                "step",
                "value",
                "wall_time",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {output}")
    print("Total observations:", len(rows))


if __name__ == "__main__":
    main()
