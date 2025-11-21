"""Commands for cleaning up empty directory trees."""

from fnmatch import fnmatch
from pathlib import Path

import click


def get_all_dirs_bottom_up(root_path):
    """Get all directories under root, sorted deepest first."""
    root = Path(root_path)
    dirs = [d for d in root.rglob("*") if d.is_dir()]
    return sorted(dirs, key=lambda p: len(p.parts), reverse=True)


def get_dir_contents(dir_path):
    """Get directory contents split into files and subdirs."""
    contents = list(dir_path.iterdir())
    files = [item for item in contents if item.is_file()]
    has_subdirs = any(item.is_dir() for item in contents)
    return files, has_subdirs


@click.command()
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--remove",
    "remove_patterns",
    type=str,
    multiple=True,
    help="Pattern of files to remove from leaf directories (can be specified multiple times)",
)
def cleanup(path, remove_patterns):
    """Clean up empty directories in a tree.

    Scans the directory tree bottom-up and removes empty directories.
    Directories containing only files are reported but not removed.

    Examples:

        # Remove empty directories
        tbtools cleanup path/to/logs/

        # Also remove *.gin files from leaf directories before cleanup
        tbtools cleanup path/to/logs/ --remove "*.gin"

        # Remove multiple file types
        tbtools cleanup path/to/logs/ --remove "*.gin" --remove "*.yaml"
    """
    click.echo(f"Cleaning up: {path}\n")

    dirs = get_all_dirs_bottom_up(path)

    if not dirs:
        click.echo("No subdirectories found.")
        return

    removed_count = 0
    skipped_count = 0

    for dir_path in dirs:
        if not dir_path.exists():
            continue

        files, has_subdirs = get_dir_contents(dir_path)

        # Skip non-leaf directories
        if has_subdirs:
            continue

        # Check if removing matching files would empty the directory
        if remove_patterns:
            remaining = [f for f in files if not any(fnmatch(f.name, p) for p in remove_patterns)]
            if not remaining:
                # All files match patterns - safe to delete and remove directory
                for f in files:
                    try:
                        f.unlink()
                        click.echo(f"  Deleted: {f.relative_to(path)}")
                    except Exception as e:
                        click.echo(f"  Error deleting {f}: {e}", err=True)
                files = []

        # Try to remove if empty
        if not files:
            try:
                dir_path.rmdir()
                click.echo(f"  Removed: {dir_path.relative_to(path)}")
                removed_count += 1
            except Exception as e:
                click.echo(f"  Error removing {dir_path}: {e}", err=True)
            continue

        # Report directories with remaining files
        if files:
            file_names = ", ".join(f.name for f in files[:5])
            if len(files) > 5:
                file_names += f", ... ({len(files)} files)"
            click.echo(f"  Skipped: {dir_path.relative_to(path)} (contains: {file_names})")
            skipped_count += 1

    click.echo(f"\nRemoved {removed_count} directories, skipped {skipped_count}.")
