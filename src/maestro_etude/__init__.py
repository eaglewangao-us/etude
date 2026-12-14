"""etude: chip spec delivery and LLM inference operator measurement."""

from __future__ import annotations

import os
import pathlib

__version__ = "0.1.0.dev0"


class EtudeError(Exception):
    """etude refuses to run as asked (wrong device, missing capability, mismatched input).
    The message says why; the command line prints it and exits non-zero."""


def repo_root() -> pathlib.Path:
    """Directory holding operators/ and schema/.

    ETUDE_ROOT overrides it; otherwise walk up from this file (source checkout or
    editable install).
    """
    env = os.environ.get("ETUDE_ROOT")
    if env:
        return pathlib.Path(env).resolve()
    here = pathlib.Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "operators").is_dir() and (parent / "schema").is_dir():
            return parent
    raise RuntimeError("cannot locate the etude root (operators/, schema/); set ETUDE_ROOT")
