"""Commands for inspecting PyTorch Lightning checkpoint files."""

from pathlib import Path

import click
import torch


def inspect_checkpoint(ckpt_path, base_path=None, show_dtypes=False):
    """Inspect a PyTorch Lightning checkpoint file."""
    if base_path:
        relative_path = ckpt_path.relative_to(base_path)
    else:
        relative_path = ckpt_path.name

    print(f"\n{'='*60}")
    print(f"Checkpoint: {relative_path}")
    print(f"{'='*60}")

    ckpt = torch.load(ckpt_path, map_location="cpu")

    print(f"Keys: {list(ckpt.keys())}")
    print("\nMetadata:")

    metadata_keys = ["epoch", "global_step"]
    for key in metadata_keys:
        if key in ckpt:
            print(f"  {key}: {ckpt[key]:_}")

    # Check _batches_that_stepped in loops state
    if "loops" in ckpt:
        batches = ckpt["loops"]["fit_loop"]["epoch_loop.state_dict"].get(
            "_batches_that_stepped"
        )
        print(f"  _batches_that_stepped: {batches:_}    <= TensorBoard step")

    # Check weight dtypes
    if show_dtypes and "state_dict" in ckpt:
        print("\nWeight dtypes (sample):")
        state_dict = ckpt["state_dict"]
        sample_keys = list(state_dict.keys())[:5]
        for key in sample_keys:
            tensor = state_dict[key]
            if isinstance(tensor, torch.Tensor):
                print(f"  {key}: {tensor.dtype}")


@click.command()
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--dtypes", is_flag=True, help="Show weight dtypes (sample)")
def inspect(paths, dtypes):
    """Inspect PyTorch Lightning checkpoint file(s) or directory.

    Provide one or more checkpoint files or directories to inspect.
    Directories will be searched recursively for .ckpt files.
    """
    # If a directory is given, find all .ckpt files recursively
    ckpt_files = []
    base_paths = {}  # Map each ckpt to its base path
    for path in paths:
        if path.is_dir():
            found = sorted(path.rglob("*.ckpt"))
            ckpt_files.extend(found)
            for ckpt in found:
                base_paths[ckpt] = path
        else:
            ckpt_files.append(path)
            base_paths[path] = None

    for ckpt_path in ckpt_files:
        inspect_checkpoint(ckpt_path, base_paths.get(ckpt_path), dtypes)
