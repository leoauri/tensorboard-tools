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

The `tbtools` command provides subcommands for inspecting and managing training artifacts:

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

Inspect TensorBoard event files (pass either a directory or any file in it):

```bash
# Inspect event files in a directory
tbtools tfevents inspect path/to/tensorboard/logs/

# Or pass any tfevents file (inspects its parent directory)
tbtools tfevents inspect path/to/logs/events.out.tfevents.1234567890.hostname
```

**Output includes:**
- Available scalar metrics
- Logging details (first/last step, timestamps, values)
- File timestamps and sizes

### Finding and Managing TensorBoard Runs

Find TensorBoard runs and optionally filter or move them based on training progress:

```bash
# List all runs with their max steps
tbtools tfevents find path/to/logs/

# Find runs that didn't progress far (less than 1000 steps)
tbtools tfevents find path/to/logs/ --max-steps 1000

# Move incomplete runs to an archive folder
tbtools tfevents find path/to/logs/ --max-steps 1000 --move ./archive
```

**Features:**
- Works with any directory structure (identifies runs as directories containing event files)
- Displays runs incrementally as they're found
- Shows maximum training step and directory size for each run
- Optimized to skip large runs quickly when filtering
- Preserves directory structure when moving
- Automatically copies parent directory files (e.g., `config.gin`) to maintain context

### Cleaning Up Empty Directories

After moving runs, clean up empty directories left behind:

```bash
# Remove empty directories
tbtools cleanup path/to/logs/

# Also remove specific files (e.g., config files) from leaf directories
tbtools cleanup path/to/logs/ --remove "*.gin"

# Remove multiple file types
tbtools cleanup path/to/logs/ --remove "*.gin" --remove "*.yaml"
```

**Behavior:**
- Scans tree bottom-up (deepest directories first)
- Removes empty directories
- Reports (but does not remove) directories containing only files
- With `--remove`, only deletes files if *all* files in a leaf directory match the patterns (resulting in removal of the directory)

## Examples

```bash
# Check training progress across multiple checkpoints
tbtools checkpoint inspect runs/experiment-1/checkpoints/

# Verify TensorBoard logging
tbtools tfevents inspect runs/experiment-1/tensorboard/

# Compare checkpoint metadata with dtypes
tbtools checkpoint inspect checkpoint-epoch=10.ckpt --dtypes

# Clean up failed or incomplete training runs
tbtools tfevents find output/ --max-steps 500 --move ./archive/incomplete

# Then remove empty directories and leftover config files
tbtools cleanup output/ --remove "*.gin" --remove "hparams.yaml"
```
