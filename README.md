# TensorBoard Tools

CLI tools for inspecting PyTorch Lightning checkpoints and TensorBoard event logs.

## Installation

Install from the workspace:

```bash
uv sync
```

Or install as a standalone package:

```bash
uv pip install .
```

## Usage

The `tbtools` command provides two main subcommands for inspection:

### Checkpoint Inspection

Inspect PyTorch Lightning checkpoint files (`.ckpt`):

```bash
# Inspect a single checkpoint
tbtools checkpoint inspect path/to/checkpoint.ckpt

# Inspect multiple checkpoints
tbtools checkpoint inspect checkpoint1.ckpt checkpoint2.ckpt

# Recursively inspect all checkpoints in a directory
tbtools checkpoint inspect path/to/checkpoints/

# Show weight dtypes
tbtools checkpoint inspect checkpoint.ckpt --dtypes
```

**Output includes:**
- Checkpoint keys
- Metadata (epoch, global_step, batches_that_stepped)
- Optional: Weight dtypes sample

### TensorBoard Event Inspection

Inspect TensorBoard event files:

```bash
# Inspect event files in a directory
tbtools event inspect path/to/tensorboard/logs/

# Inspect a specific event file (will use parent directory)
tbtools event inspect path/to/logs/events.out.tfevents.1234567890.hostname
```

**Output includes:**
- Available scalar metrics
- Logging details (first/last step, timestamps, values)
- File timestamps and sizes

## Examples

```bash
# Check training progress across multiple checkpoints
tbtools checkpoint inspect runs/experiment-1/checkpoints/

# Verify TensorBoard logging
tbtools event inspect runs/experiment-1/tensorboard/

# Compare checkpoint metadata with dtypes
tbtools checkpoint inspect checkpoint-epoch=10.ckpt --dtypes
```

## Development

This package is part of a uv workspace. To develop:

```bash
# From the parent project
uv sync

# Run the CLI
tbtools --help
```
