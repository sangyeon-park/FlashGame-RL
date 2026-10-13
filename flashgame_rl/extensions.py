"""Explicit extension loading for CLI and Python API."""
import argparse
import importlib
import sys

def load_cli_plugins():
    """Consume --plugin module before algorithm-specific parsers see argv.

    Modules register Game/Model/AlgorithmDefinition instances on import.
    Loading is explicit; installed packages cannot silently register code.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--plugin', action='append', default=[])
    args, remaining = parser.parse_known_args(sys.argv[1:])
    for module in args.plugin:
        importlib.import_module(module)
    sys.argv[1:] = remaining
