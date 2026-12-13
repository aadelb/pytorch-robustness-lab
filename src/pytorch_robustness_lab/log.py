"""Logging configuration for the ``rlab`` command line tool.

Diagnostics go through :mod:`logging` only; the package never prints. The
format is deliberately greppable: ``key=value`` pairs are used in metric
messages so runs can be diffed line by line.
"""

from __future__ import annotations

import logging
import sys

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"


def configure_logging(level: str) -> None:
    """Configure the root logger exactly once per process.

    ``force=True`` keeps repeated in-process invocations (as used by the CLI
    tests) from stacking duplicate handlers.
    """
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=LOG_FORMAT,
        datefmt=DATE_FORMAT,
        stream=sys.stderr,
        force=True,
    )
