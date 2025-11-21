"""Commands for finding and managing TensorBoard runs."""

import shutil
import sys
from pathlib import Path

import click

try:
    from tensorboard.backend.event_processing import event_accumulator
except ImportError:
    event_accumulator = None


def get_directory_size(path):
    """Calculate total size of a directory in bytes."""
    total = 0
    for item in Path(path).rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def format_size(bytes_size):
    """Format bytes as human-readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if bytes_size < 1024.0:
            return f"{bytes_size:.1f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.1f} TB"


@click.command()
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--max-steps",
    type=int,
    help="Filter runs with maximum step less than this threshold",
)
@click.option(
    "--move",
    type=click.Path(path_type=Path),
    help="Move filtered runs to this destination directory",
)
def find(path, max_steps, move):
    """Find TensorBoard runs and optionally filter/move them.

    Scans the given path for directories containing TensorBoard event files.
    Each directory with event files is considered one run.

    Examples:

        # List all runs
        tbtools find /path/to/logs

        # Find runs with less than 1000 steps
        tbtools find /path/to/logs --max-steps 1000

        # Move short runs to archive
        tbtools find /path/to/logs --max-steps 1000 --move ./archive
    """
    if event_accumulator is None:
        click.echo(
            "ERROR: tensorboard not installed. Install with: pip install tensorboard",
            err=True,
        )
        sys.exit(1)

    click.echo(f"Scanning for runs in: {path}\n")

    # Find all directories containing event files
    root = Path(path)
    event_dirs = set()
    click.echo("Finding event files...")
    for event_file in root.rglob("events.out.tfevents.*"):
        event_dirs.add(event_file.parent)

    if not event_dirs:
        click.echo("No runs found.")
        return

    click.echo(f"Found {len(event_dirs)} runs. Processing...\n")

    # Display header
    click.echo("=" * 100)
    click.echo(f"{'Path':<60} {'Max Step':>12} {'Size':>12}")
    click.echo("=" * 100)

    # Process and display runs as we find them
    runs = []
    total_size = 0

    for event_dir in sorted(event_dirs):
        try:
            ea = event_accumulator.EventAccumulator(str(event_dir))
            ea.Reload()

            # Find max step across all scalar metrics
            # Early exit if filtering and we exceed threshold
            max_step = 0
            scalar_tags = ea.Tags().get("scalars", [])
            skip_run = False

            for tag in scalar_tags:
                events = ea.Scalars(tag)
                if events:
                    last_step = events[-1].step
                    max_step = max(max_step, last_step)

                    # Early exit optimization: if filtering and already over threshold, skip
                    if max_steps is not None and max_step >= max_steps:
                        skip_run = True
                        break

            if skip_run:
                continue

            size = get_directory_size(event_dir)

            # Show path relative to search root
            try:
                rel_path = event_dir.relative_to(path)
            except ValueError:
                rel_path = event_dir

            # Display immediately
            click.echo(f"{str(rel_path):<60} {max_step:>12} {format_size(size):>12}")

            runs.append((event_dir, max_step, size))
            total_size += size

        except Exception as e:
            click.echo(f"Warning: Failed to read {event_dir}: {e}", err=True)
            continue

    click.echo("=" * 100)
    if max_steps is not None:
        click.echo(f"Total: {len(runs)} runs with max steps < {max_steps}, {format_size(total_size)}")
    else:
        click.echo(f"Total: {len(runs)} runs, {format_size(total_size)}")

    if not runs:
        return

    # Move if requested
    if move:
        move_dest = Path(move)
        click.echo(f"\nMoving {len(runs)} runs to: {move_dest}")

        for run_dir, _, _ in runs:
            # Preserve relative path structure
            try:
                rel_path = run_dir.relative_to(path)
            except ValueError:
                # If run_dir is not under path, use just the directory name
                rel_path = run_dir.name

            dest = move_dest / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)

            # Copy any files from parent directories (e.g., config.gin)
            # Walk up from run_dir to the search root
            current = run_dir.parent
            while current != path.parent and current.is_relative_to(path):
                for item in current.iterdir():
                    if item.is_file():
                        # Calculate where this file should go in the destination
                        file_rel_path = item.relative_to(path)
                        file_dest = move_dest / file_rel_path

                        # Copy if it doesn't exist yet
                        if not file_dest.exists():
                            file_dest.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(str(item), str(file_dest))

                current = current.parent

            try:
                shutil.move(str(run_dir), str(dest))
                click.echo(f"  Moved: {rel_path}")
            except Exception as e:
                click.echo(f"  Error moving {rel_path}: {e}", err=True)

        click.echo(f"\nCompleted moving {len(runs)} runs.")
