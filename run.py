from pathlib import Path

from prototype.benchmarking.benchmark import (
    BenchmarkResult,
    run_benchmark,
    save_memory_trace,
    save_summary_results,
)
from prototype.benchmarking.plotting import BenchmarkPlotter
from prototype.benchmarking.scenarios import SCENARIOS


def print_result(
    result: BenchmarkResult,
) -> None:
    """Print one benchmark summary."""

    print(f"\nScenario: {result.scenario}")

    print(
        "Dimensions:",
        f"{result.households} households,",
        f"{result.individuals} individuals,",
        f"{result.firms} firms,",
        f"{result.industries} industries,",
        f"{result.months} months",
    )

    print(
        "Simulation time:",
        f"{result.simulation_seconds:.4f} seconds",
    )

    print(
        "Average time per month:",
        f"{result.seconds_per_month:.6f} seconds",
    )

    print(
        "Peak memory increase:",
        f"{result.peak_memory_increase_mb:.2f} MiB",
    )

    print(
        "Retained array memory:",
        f"{result.retained_array_memory_mb:.2f} MiB",
    )


def main() -> None:
    results_directory = (
            Path("results")
            / "development"
            / "clean_baseline_check"
    )
    
    summary_results: list[
        BenchmarkResult
    ] = []

    for scenario_name, config in SCENARIOS.items():
        print(
            f"\nRunning baseline scenario: "
            f"{scenario_name}"
        )

        result, memory_trace = run_benchmark(
            scenario_name=scenario_name,
            config=config,
            implementation="baseline",
        )

        summary_results.append(result)
        print_result(result)

        trace_path = (
            results_directory
            / "memory_traces"
            / f"{scenario_name}_baseline.csv"
        )

        save_memory_trace(
            points=memory_trace,
            output_path=trace_path,
        )

        graph_path = (
            results_directory
            / "figures"
            / f"{scenario_name}_baseline_memory.png"
        )

        BenchmarkPlotter.plot_memory_trace(
            points=memory_trace,
            output_path=graph_path,
            title=(
                "Baseline memory growth: "
                + scenario_name.replace("_", " ")
            ),
        )

        print(
            "Memory graph:",
            graph_path,
        )

    summary_path = (
        results_directory
        / "baseline_summary.csv"
    )

    save_summary_results(
        results=summary_results,
        output_path=summary_path,
    )

    print(
        "\nSaved benchmark summary to:",
        summary_path.resolve(),
    )


if __name__ == "__main__":
    main()