"""Commands for inspecting TensorBoard event files."""

import sys
from datetime import datetime
from pathlib import Path

import click

try:
    from tensorboard.backend.event_processing import event_accumulator
except ImportError:
    event_accumulator = None


def inspect_tfevents(dir_path):
    """Inspect a TensorBoard events file."""
    print(f"Inspecting directory: {dir_path}\n")

    # Load the event file
    ea = event_accumulator.EventAccumulator(str(dir_path))
    ea.Reload()

    # Print available tags
    print("=" * 80)
    print("AVAILABLE METRICS:")
    print("=" * 80)

    scalar_tags = ea.Tags()["scalars"]
    print(f"\nScalar metrics ({len(scalar_tags)}):")
    for tag in sorted(scalar_tags):
        print(f"  - {tag}")

    # For each scalar, show first and last logged values
    print("\n" + "=" * 80)
    print("LOGGING DETAILS:")
    print("=" * 80)

    for tag in sorted(scalar_tags):
        events = ea.Scalars(tag)
        if events:
            first = events[0]
            last = events[-1]
            print(f"\n{tag}:")
            print(f"  Total events: {len(events)}")
            print(
                f"  First: step {first.step} @ {datetime.fromtimestamp(first.wall_time)}"
            )
            print(
                f"  Last:  step {last.step} @ {datetime.fromtimestamp(last.wall_time)}"
            )
            print(f"  Last value: {last.value:.6f}")

    # Check file timestamps
    print("\n" + "=" * 80)
    print("FILE TIMESTAMPS:")
    print("=" * 80)

    for event_file in sorted(Path(dir_path).glob("events.out.tfevents.*")):
        stat = event_file.stat()
        print(f"\n{event_file.name}:")
        print(f"  Size: {stat.st_size / (1024*1024):.2f} MB")
        print(f"  Modified: {datetime.fromtimestamp(stat.st_mtime)}")


@click.command()
@click.argument("path", type=click.Path(exists=True, path_type=Path))
def inspect(path):
    """Inspect TensorBoard event file or directory.

    If a file is provided, its parent directory will be inspected.
    If a directory is provided, it will be inspected directly.
    """
    if event_accumulator is None:
        click.echo(
            "ERROR: tensorboard not installed. Install with: pip install tensorboard",
            err=True,
        )
        sys.exit(1)

    if path.is_dir():
        inspect_tfevents(path)
    else:
        inspect_tfevents(path.parent)
