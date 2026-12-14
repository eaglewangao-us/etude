"""The publishable-hardware list (publishable_hardware.toml): cards whose results
`etude report html --public` may publish.

etude keeps no nominal specs: it is a measuring tool, so it reports what it
measured and what the card reports about itself, and needs no figure someone has to look up
and keep current. Nothing it computes needs one either: efficiencies use measured peaks, the
physical guard the theoretical memory bandwidth the device reports. Comparisons against
vendor-claimed nominal specs are left outside etude.
"""

from __future__ import annotations

from typing import Any

from maestro_etude import _toml, repo_root


def publishable() -> dict[str, dict[str, Any]]:
    doc = _toml.load_path(repo_root() / "publishable_hardware.toml")
    return {h["model"]: h for h in doc.get("hardware", [])}
