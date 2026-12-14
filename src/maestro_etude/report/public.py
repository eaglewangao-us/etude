"""`report html --public`: strip internal details, refuse what may not be published.

Refusing is the only behaviour: no silent downgrade.
"""

from __future__ import annotations

import copy
from typing import Any

from maestro_etude import hardware

STRIP_TOP = ("host", "_source")


class Unpublishable(ValueError):
    """`--public` refused: the records may not be published as they are."""


def gate(records: list[dict[str, Any]]) -> list[str]:
    """Reasons this set of records may not be published. Empty means publishable."""
    reasons: list[str] = []
    allowed = hardware.publishable()
    models = {r["device"]["model"] for r in records}
    for m in sorted(models - set(allowed)):
        reasons.append(f"hardware {m!r} is not in publishable_hardware.toml")
    for r in records:
        ss = r.get("shape_set")
        if ss is not None and not ss.get("public"):
            reasons.append(f"{r['_source']}: shape set {ss.get('name')!r} is not the public set")
            break
    for r in records:
        impl = r.get("impl")
        if impl and impl.get("role") == "under_test" and not impl.get("public"):
            reasons.append(
                f"{r['_source']}: implementation {impl.get('name')!r} is not in the etude repository, "
                "so others cannot reproduce the result"
            )
            break
    for r in records:
        sw = r.get("software") or {}
        if sw.get("in_container") is True and not sw.get("container_image"):
            reasons.append(
                f"{r['_source']}: measured in a container whose image was not given "
                "(ETUDE_CONTAINER_IMAGE), so others cannot rebuild the environment"
            )
            break
    for r in records:
        ex = r.get("exclusivity") or {}
        if not ex.get("evidence"):
            reasons.append(f"{r['_source']}: no device exclusivity evidence")
            break
        if ex.get("other_processes_seen"):
            reasons.append(
                f"{r['_source']}: other compute processes were on the device during measurement"
            )
            break
    return reasons


def redact(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in records:
        r = copy.deepcopy(r)
        for k in STRIP_TOP:
            r.pop(k, None)
        if isinstance(r.get("shape_set"), dict):
            r["shape_set"].pop("path", None)
        if isinstance(r.get("impl"), dict):
            r["impl"].pop("path", None)
        if isinstance(r.get("device"), dict):
            r["device"].pop("visible_devices_env", None)
            r["device"].pop("uuid", None)  # strip hardware serial identifiers from public reports
        out.append(r)
    return out
