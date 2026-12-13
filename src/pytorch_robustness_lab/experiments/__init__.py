"""Experiment runners: one module per ``rlab`` subcommand.

Each runner takes a frozen config, trains what it needs, writes JSON + PNG
artefacts under ``results/<name>/`` and returns the JSON payload.
"""
