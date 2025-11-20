"""CLI entry point for tensorboard-tools."""

import click

from tensorboard_tools.commands import checkpoint, event


@click.group()
def main():
    """TensorBoard tools for inspecting checkpoints and event logs."""
    pass


@main.group()
def checkpoint_group():
    """Commands for inspecting PyTorch Lightning checkpoints."""
    pass


@main.group()
def event_group():
    """Commands for inspecting TensorBoard event files."""
    pass


# Register checkpoint commands
checkpoint_group.add_command(checkpoint.inspect, name="inspect")

# Register event commands
event_group.add_command(event.inspect, name="inspect")

# Register groups with shorter names
main.add_command(checkpoint_group, name="checkpoint")
main.add_command(event_group, name="event")


if __name__ == "__main__":
    main()
