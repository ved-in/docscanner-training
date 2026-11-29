"""Read the model section from a project-level JSON settings file.

Training and data settings stay in the top-level config sections; model modules
receive only the architecture values returned by load().
"""

import json
from pathlib import Path


def load(name):
    """Return the model section from a project-level config file."""
    path = Path(__file__).resolve().parent.parent / name
    with path.open() as f:
        return json.load(f)["model"]
