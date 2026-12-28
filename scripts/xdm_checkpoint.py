"""C3 local checkpoint format. Integrity for accidental corruption, not authentication."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from scripts.xdm_lifecycle import BUDGET, Curriculum, Trial


def save(path: Path, trial: Trial) -> None:
    """Publish one complete snapshot by replacement within a local directory."""
    blob = trial.snapshot()
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
        try:
            temp.write(blob)
            temp.flush()
            os.fsync(temp.fileno())
            temp.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--active-only', action='store_true')
    args = parser.parse_args()
    trial = Trial.restore(Curriculum(active_only=args.active_only), args.source.read_bytes())
    trial.run_to(BUDGET)
    trial.decide()
    save(args.destination, trial)


if __name__ == '__main__':
    main()
