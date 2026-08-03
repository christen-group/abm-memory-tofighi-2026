import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import psutil

from prototype.timeseries import BaselineTimeSeries

if TYPE_CHECKING:
    from prototype.model import MiniModel


BYTES_PER_MEBIBYTE = 1024**2


def retained_array_bytes(
    *time_series_objects: BaselineTimeSeries,
) -> int:
    """Count the payload bytes of retained NumPy arrays."""

    seen_array_ids: set[int] = set()
    total_bytes = 0

    for time_series in time_series_objects:
        for history in time_series.data.values():
            for value in history:
                if not isinstance(value, np.ndarray):
                    continue

                array_id = id(value)

                if array_id in seen_array_ids:
                    continue

                seen_array_ids.add(array_id)
                total_bytes += value.nbytes

    return total_bytes


@dataclass(frozen=True)
class MemoryTracePoint:
    """Memory measurements for one simulation month."""

    implementation: str
    scenario: str
    month: int
    process_memory_mb: float
    process_memory_increase_mb: float
    retained_array_memory_mb: float


class MemoryTraceRecorder:
    """Record memory usage throughout one simulation."""

    def __init__(
        self,
        scenario: str,
        implementation: str,
        baseline_rss: int,
    ) -> None:
        self.scenario = scenario
        self.implementation = implementation
        self.baseline_rss = baseline_rss

        self.process = psutil.Process(os.getpid())
        self.points: list[MemoryTracePoint] = []

    def record(self, model: "MiniModel") -> None:
        """Record memory after the current simulation month."""

        current_rss = self.process.memory_info().rss

        retained_bytes = retained_array_bytes(
            model.households.ts,
            model.firms.ts,
            model.individuals.ts,
        )

        self.points.append(
            MemoryTracePoint(
                implementation=self.implementation,
                scenario=self.scenario,
                month=model.month,
                process_memory_mb=(
                    current_rss / BYTES_PER_MEBIBYTE
                ),
                process_memory_increase_mb=(
                    max(
                        0,
                        current_rss - self.baseline_rss,
                    )
                    / BYTES_PER_MEBIBYTE
                ),
                retained_array_memory_mb=(
                    retained_bytes / BYTES_PER_MEBIBYTE
                ),
            )
        )