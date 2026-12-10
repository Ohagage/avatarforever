"""Optional per-step wall time and VRAM recorder for one sequential inference run.

Steps must not nest: each step resets the CUDA peak-memory counter when it begins.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

_GIB = 1024**3


@dataclass
class StepRecord:
    name: str
    section: str
    start_s: float
    seconds: float
    allocated_gib: float
    peak_allocated_gib: float
    device_used_gib: float
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class _OpenStep:
    name: str
    section: str
    start: float
    meta: dict[str, Any]


class StepTimer:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.records: list[StepRecord] = []
        self.t0 = time.perf_counter()
        self.wall_t0 = time.time()
        self._open: _OpenStep | None = None

    def begin(self, name: str, section: str, **meta: Any) -> _OpenStep:  # noqa: ANN401
        if self._open is not None:
            raise RuntimeError(f"Step {name!r} started while {self._open.name!r} is still open.")
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self._open = _OpenStep(name=name, section=section, start=time.perf_counter(), meta=meta)
        return self._open

    def end(self, step: _OpenStep) -> StepRecord:
        torch.cuda.synchronize(self.device)
        end = time.perf_counter()
        free, total = torch.cuda.mem_get_info(self.device)
        record = StepRecord(
            name=step.name,
            section=step.section,
            start_s=step.start - self.t0,
            seconds=end - step.start,
            allocated_gib=torch.cuda.memory_allocated(self.device) / _GIB,
            peak_allocated_gib=torch.cuda.max_memory_allocated(self.device) / _GIB,
            device_used_gib=(total - free) / _GIB,
            meta=step.meta,
        )
        self.records.append(record)
        self._open = None
        return record

    @contextmanager
    def step(self, name: str, section: str, **meta: Any) -> Iterator[None]:  # noqa: ANN401
        open_step = self.begin(name, section, **meta)
        try:
            yield
        finally:
            self.end(open_step)

    def write_json(self, path: Path, **run_meta: Any) -> None:  # noqa: ANN401
        _, total = torch.cuda.mem_get_info(self.device)
        payload = {
            "wall_t0": self.wall_t0,
            "device_name": torch.cuda.get_device_name(self.device),
            "device_total_gib": total / _GIB,
            "total_s": time.perf_counter() - self.t0,
            "run": run_meta,
            "steps": [asdict(record) for record in self.records],
        }
        path.write_text(json.dumps(payload, indent=2))


_active: StepTimer | None = None


def set_step_timer(timer: StepTimer | None) -> None:
    global _active  # noqa: PLW0603
    _active = timer


def begin_step(name: str, section: str, **meta: Any) -> _OpenStep | None:  # noqa: ANN401
    return _active.begin(name, section, **meta) if _active is not None else None


def end_step(step: _OpenStep | None) -> None:
    if _active is not None and step is not None:
        _active.end(step)


@contextmanager
def timed_step(name: str, section: str, **meta: Any) -> Iterator[None]:  # noqa: ANN401
    if _active is None:
        yield
        return
    with _active.step(name, section, **meta):
        yield
