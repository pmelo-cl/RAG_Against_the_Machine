"""Entry point: uv run python -m src <command> [options]."""

import fire

from .cli import RagCli


def main() -> None:
    """Dispatch the command line to the RagCli commands."""
    fire.Fire(RagCli, name="src")


if __name__ == "__main__":
    main()
