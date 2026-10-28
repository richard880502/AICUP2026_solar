"""Shares typed path arguments across project command-line tools.

Usage: cli.add_required_paths(parser, ("--source", "--output"))
"""

import argparse
import pathlib


def add_required_paths(
    parser: argparse.ArgumentParser,
    names: tuple[str, ...],
) -> None:
    """Adds required options that parse their values as pathlib paths."""
    for name in names:
        parser.add_argument(
            name,
            type=pathlib.Path,
            required=True,
        )
