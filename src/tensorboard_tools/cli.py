"""CLI entry point for tensorboard-tools."""

import click

from tensorboard_tools.commands import checkpoint, cleanup, find, tfevents


@click.group()
def main():
    """TensorBoard tools for inspecting checkpoints and event logs."""
    pass


@main.group()
def checkpoint_group():
    """Commands for inspecting PyTorch Lightning checkpoints."""
    pass


@main.group()
def tfevents_group():
    """Commands for inspecting TensorBoard event files."""
    pass


# Register checkpoint commands
checkpoint_group.add_command(checkpoint.inspect, name="inspect")
checkpoint_group.add_command(checkpoint.latest, name="latest")

# Register tfevents commands
tfevents_group.add_command(tfevents.inspect, name="inspect")
tfevents_group.add_command(find.find, name="find")

# Register groups with shorter names
main.add_command(checkpoint_group, name="checkpoint")
main.add_command(tfevents_group, name="tfevents")

# Register standalone commands
main.add_command(cleanup.cleanup, name="cleanup")


if __name__ == "__main__":
    main()
