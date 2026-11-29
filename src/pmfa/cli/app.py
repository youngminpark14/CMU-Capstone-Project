"""``pmfa``: the single command-line entry point."""

from __future__ import annotations

import importlib

import typer

from pmfa import __version__

COMMAND_MODULES = (
    "pmfa.cli.replay",
    "pmfa.cli.data",
    "pmfa.cli.backtest",
    "pmfa.cli.live",
    "pmfa.cli.ask",
    "pmfa.cli.oversight",
    "pmfa.cli.state",
)

app = typer.Typer(
    name="pmfa",
    help="Forecast Kalshi prediction markets and size positions on them. Educational project; mock funds only.",
    no_args_is_help=True,
    add_completion=False,
)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"pmfa {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show the version and exit."
    ),
) -> None:
    """Forecast Kalshi prediction markets and size positions on them."""


def _register_commands() -> None:
    for name in COMMAND_MODULES:
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name == name:
                continue
            raise
        module.register(app)


_register_commands()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
