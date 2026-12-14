"""A measurement session: one run of `etude spec`, `compare` or `bench` on one device.

Everything the three layers share lives here, so each layer only measures:

- the backend and device, refused unless the backend recognizes the device and the
  requested indexes are among those this process sees;
- exclusivity evidence, read *before* this process opens a device context and again at
  the end;
- telemetry, sampled for the whole session and summarised per record window;
- provenance and the run id, stamped on every record;
- writing the records as JSONL once the measurement is over.

    with Session(detect_backend(), device_index=0) as s:
        t0 = s.mark()
        ...                                   # measure through s.backend on s.device
        s.add("perf", payload, window=(t0, s.mark()))
    s.write("perf.jsonl")
"""

from __future__ import annotations

import pathlib
from collections.abc import Sequence
from typing import Any

from maestro_etude import EtudeError, provenance
from maestro_etude.backends.base import Backend
from maestro_etude.results import write_jsonl


class Session:
    def __init__(self, backend: Backend, device_index: int = 0, peers: Sequence[int] = ()) -> None:
        self.backend = backend
        if not backend.available():
            raise EtudeError(
                f"backend {backend.name} found no usable device. etude only runs on hardware it "
                "has a verified backend for."
            )
        check_device_indexes(backend, device_index, peers)
        self.devices = [backend.device(i) for i in (device_index, *peers)]
        # Read before this process creates a device context, so "before" shows the others
        # only. Recognizing the backend has read device names by now; if that opened a
        # context, the evidence says so (provenance.Exclusivity.finish).
        self._exclusivity = provenance.Exclusivity(backend, self.devices)
        self.device = self.devices[0]
        backend.set_device(self.device)
        self.info: dict[str, Any] = backend.info(self.device)
        self.run_id = provenance.new_run_id()
        self.telemetry = backend.telemetry(self.device)
        self._records: list[tuple[str, dict[str, Any], tuple[float, float] | None]] = []
        self._exclusivity_record: dict[str, Any] | None = None

    def __enter__(self) -> Session:
        self.telemetry.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.telemetry.stop()

    def mark(self) -> float:
        """A timestamp on the telemetry clock, to open or close a record's window."""
        return self.telemetry.mark()

    def add(
        self, kind: str, payload: dict[str, Any], window: tuple[float, float] | None = None
    ) -> None:
        """Queue one record. `window` selects the telemetry it carries; None for no telemetry."""
        self._records.append((kind, payload, window))

    def write(self, path: str | pathlib.Path) -> int:
        """Stamp provenance on every queued record and append them to path. Call after the
        measurement: exclusivity is read again here, the second half of its evidence."""
        if self._exclusivity_record is None:
            self._exclusivity_record = self._exclusivity.finish()
        # after the run: whatever it loaded is listed
        software = provenance.software_info(self.backend.env_prefixes)
        recs = [
            provenance.base_record(
                kind,
                self.run_id,
                self.backend.name,
                self.info,
                software,
                self._exclusivity_record,
                self.telemetry.summary(*window) if window else {"available": False},
            )
            | payload
            for kind, payload, window in self._records
        ]
        return write_jsonl(path, recs)


def check_device_indexes(backend: Backend, device_index: int, peers: Sequence[int]) -> None:
    n = backend.device_count()
    for i in (device_index, *peers):
        if not 0 <= i < n:
            raise EtudeError(
                f"device {i} was requested, but this process sees {n} {backend.name} device(s), "
                f"indexes 0 to {n - 1}. Indexes count the devices visible to this process."
            )
    if device_index in peers:
        raise EtudeError(f"the peer device must differ from the measured device {device_index}")
