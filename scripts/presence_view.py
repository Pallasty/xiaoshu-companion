"""Explicit foreground projection for the registered Windows AB node only."""
import argparse
from pathlib import Path
import sqlite3

from server import presence_view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('registry', type=Path)
    parser.add_argument('source', type=Path)
    args = parser.parse_args()
    try:
        presence_view.publish(args.root, args.source, args.registry)
    except (KeyError, ValueError, OSError, RuntimeError, sqlite3.Error):
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
