"""Where SkewerJAX looks for data that is not part of the package, overridable by an environment variable.

* ``DATA_DIR``: the folder that holds the simulation snapshots (``TNG50-4/``, and ``TNG50-3/``, ``TNG50-2/``, ...),
  each with its ``snapdir_XXX``; ``$SKEWERJAX_DATA``, default ``/home/STORAGE``. Read only.
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("SKEWERJAX_DATA", "/home/STORAGE")).expanduser()


def snapshot_dir(simulation: str = "TNG50-4") -> Path:
    """The folder of one simulation's snapshots (``DATA_DIR / simulation``)."""
    return DATA_DIR / simulation
