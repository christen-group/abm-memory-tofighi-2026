from pathlib import Path

import matplotlib.pyplot as plt

from prototype.benchmarking.monitoring import MemoryTracePoint


class BenchmarkPlotter:
    """Create graphs from prototype benchmark results."""

    @staticmethod
    def plot_memory_trace(
        points: list[MemoryTracePoint],
        output_path: Path,
        title: str,
    ) -> None:
        """Plot memory growth throughout one simulation."""

        if not points:
            raise ValueError(
                "No memory trace points were provided."
            )

        months = [
            point.month
            for point in points
        ]

        process_memory_increase = [
            point.process_memory_increase_mb
            for point in points
        ]

        retained_array_memory = [
            point.retained_array_memory_mb
            for point in points
        ]

        figure, axis = plt.subplots(
            figsize=(9, 5)
        )

        axis.plot(
            months,
            process_memory_increase,
            label="Process memory increase",
        )

        axis.plot(
            months,
            retained_array_memory,
            label="Retained NumPy arrays",
        )

        axis.set_title(title)
        axis.set_xlabel("Simulation month")
        axis.set_ylabel("Memory usage (MiB)")
        axis.grid(True, alpha=0.3)
        axis.legend()

        figure.tight_layout()

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        figure.savefig(
            output_path,
            dpi=200,
        )

        plt.close(figure)