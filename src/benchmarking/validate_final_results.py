import csv
import statistics
from pathlib import Path

import numpy as np

RAW_PATH = Path("results/final_benchmark_raw.csv")
SUMMARY_PATH = Path("results/final_benchmark_summary.csv")
REPORT_PATH = Path("results/final_benchmark_validation_report.md")

CONFIGURATIONS = (
    "fp32_eager_nchw",
    "fp16_eager_nchw",
    "fp16_eager_channels_last",
    "fp16_compiled_nchw",
    "fp16_compiled_channels_last",
)
BATCH_SIZES = (1, 8, 16, 32)
EXPECTED_SAMPLES = 500
PREDICTION_THRESHOLD = 99.9
ACCURACY_DROP_THRESHOLD_PP = 0.2
TOLERANCE = 1e-6


def _read_csv(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _p95(values):
    return float(np.percentile(values, 95))


def _mean(values):
    return statistics.fmean(values)


def _stdev(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def _within(left, right, tolerance=TOLERANCE):
    return abs(left - right) <= tolerance


def _format_recomputed_summary(raw_rows, summary_rows):
    recomputed = []
    inconsistencies = []

    summary_lookup = {
        (row["configuration"], int(row["batch_size"])): row
        for row in summary_rows
    }

    for configuration in CONFIGURATIONS:
        for batch_size in BATCH_SIZES:
            rows = [
                row for row in raw_rows
                if row["configuration"] == configuration
                and int(row["batch_size"]) == batch_size
            ]
            key = (configuration, batch_size)

            if len(rows) != EXPECTED_SAMPLES:
                inconsistencies.append(
                    f"{configuration} batch {batch_size}: expected {EXPECTED_SAMPLES} "
                    f"samples, found {len(rows)}"
                )

            if not rows:
                recomputed.append({
                    "configuration": configuration,
                    "batch_size": batch_size,
                    "sample_count": 0,
                    "run_count": 0,
                    "latency_mean_ms": None,
                    "latency_median_ms": None,
                    "latency_p95_ms": None,
                    "latency_std_ms": None,
                    "throughput_formula_images_per_sec": None,
                    "raw_mean_throughput_images_per_sec": None,
                    "run_mean_latency_mean_ms": None,
                    "run_mean_latency_std_ms": None,
                    "run_mean_throughput_mean": None,
                    "run_mean_throughput_std": None,
                    "peak_allocated_mib": None,
                    "peak_reserved_mib": None,
                })
                continue

            latencies = [float(row["latency_ms"]) for row in rows]
            raw_throughputs = [
                float(row["throughput_images_per_sec"])
                for row in rows
            ]

            run_numbers = sorted({int(row["run"]) for row in rows})
            run_latencies = []
            run_throughputs = []
            allocated_peaks = []
            reserved_peaks = []
            for run in run_numbers:
                run_rows = [row for row in rows if int(row["run"]) == run]
                run_latency_values = [float(row["latency_ms"]) for row in run_rows]
                run_mean_latency = _mean(run_latency_values)
                run_latencies.append(run_mean_latency)
                run_throughputs.append(batch_size * 1000 / run_mean_latency)
                allocated_peaks.append(_mean([
                    float(row["peak_allocated_mib"])
                    for row in run_rows
                ]))
                reserved_peaks.append(_mean([
                    float(row["peak_reserved_mib"])
                    for row in run_rows
                ]))

            mean_latency = _mean(latencies)
            median_latency = statistics.median(latencies)
            p95_latency = _p95(latencies)
            throughput_formula = batch_size * 1000 / mean_latency
            raw_mean_throughput = _mean(raw_throughputs)

            peak_allocated = _mean(allocated_peaks)
            peak_reserved = _mean(reserved_peaks)

            summary = summary_lookup.get(key)
            if summary:
                checks = (
                    ("latency_mean_ms", mean_latency, float(summary["latency_mean_ms"])),
                    ("latency_median_ms", median_latency, float(summary["latency_median_ms"])),
                    ("latency_p95_ms", p95_latency, float(summary["latency_p95_ms"])),
                    ("latency_std_ms", _stdev(latencies), float(summary["latency_std_ms"])),
                    ("throughput_images_per_sec", throughput_formula, float(summary["throughput_images_per_sec"])),
                    ("run_mean_latency_std_ms", _stdev(run_latencies), float(summary["run_mean_latency_std_ms"])),
                    ("peak_allocated_mean_mib", peak_allocated, float(summary["peak_allocated_mean_mib"])),
                    ("peak_reserved_mean_mib", peak_reserved, float(summary["peak_reserved_mean_mib"])),
                )
                for field, calculated, recorded in checks:
                    if not _within(calculated, recorded):
                        inconsistencies.append(
                            f"{configuration} batch {batch_size}: {field} differs "
                            f"(raw={calculated:.6f}, summary={recorded:.6f})"
                        )

            recomputed.append({
                "configuration": configuration,
                "batch_size": batch_size,
                "sample_count": len(rows),
                "run_count": len(run_numbers),
                "latency_mean_ms": mean_latency,
                "latency_median_ms": median_latency,
                "latency_p95_ms": p95_latency,
                "latency_std_ms": _stdev(latencies),
                "throughput_formula_images_per_sec": throughput_formula,
                "raw_mean_throughput_images_per_sec": raw_mean_throughput,
                "run_mean_latency_mean_ms": _mean(run_latencies),
                "run_mean_latency_std_ms": _stdev(run_latencies),
                "run_mean_throughput_mean": _mean(run_throughputs),
                "run_mean_throughput_std": _stdev(run_throughputs),
                "peak_allocated_mib": peak_allocated,
                "peak_reserved_mib": peak_reserved,
            })

    return recomputed, inconsistencies


def _speedup_and_variability(recomputed):
    lookup = {
        (row["configuration"], row["batch_size"]): row
        for row in recomputed
    }
    output = []
    variability_flags = []

    for configuration in CONFIGURATIONS:
        for batch_size in BATCH_SIZES:
            candidate = lookup[(configuration, batch_size)]
            baseline = lookup[("fp32_eager_nchw", batch_size)]
            if not candidate["latency_mean_ms"] or not baseline["latency_mean_ms"]:
                continue

            latency_speedup = baseline["latency_mean_ms"] / candidate["latency_mean_ms"]
            throughput_speedup = (
                candidate["throughput_formula_images_per_sec"]
                / baseline["throughput_formula_images_per_sec"]
            )

            baseline_mean = baseline["run_mean_latency_mean_ms"]
            candidate_mean = candidate["run_mean_latency_mean_ms"]
            baseline_std = baseline["run_mean_latency_std_ms"]
            candidate_std = candidate["run_mean_latency_std_ms"]

            latency_difference = abs(candidate_mean - baseline_mean)
            variability_limit = baseline_std + candidate_std
            if configuration == "fp32_eager_nchw":
                variability_flag = "baseline"
            elif latency_difference <= variability_limit:
                variability_flag = "not resolved at 1-sigma run variability"
            else:
                variability_flag = "resolved at 1-sigma run variability"

            baseline_throughput_std = baseline["run_mean_throughput_std"]
            candidate_throughput_std = candidate["run_mean_throughput_std"]
            throughput_difference = abs(
                candidate["run_mean_throughput_mean"]
                - baseline["run_mean_throughput_mean"]
            )
            throughput_limit = baseline_throughput_std + candidate_throughput_std

            if configuration != "fp32_eager_nchw" and throughput_difference <= throughput_limit:
                throughput_variability = "not resolved at 1-sigma run variability"
            elif configuration == "fp32_eager_nchw":
                throughput_variability = "baseline"
            else:
                throughput_variability = "resolved at 1-sigma run variability"

            output.append({
                "configuration": configuration,
                "batch_size": batch_size,
                "latency_speedup": latency_speedup,
                "throughput_speedup": throughput_speedup,
                "latency_variability_flag": variability_flag,
                "throughput_variability_flag": throughput_variability,
                "baseline_run_latency_std_ms": baseline_std,
                "candidate_run_latency_std_ms": candidate_std,
                "baseline_run_throughput_std": baseline_throughput_std,
                "candidate_run_throughput_std": candidate_throughput_std,
            })

            if variability_flag != "baseline":
                variability_flags.append(
                    f"{configuration} batch {batch_size}: latency {variability_flag}; "
                    f"throughput {throughput_variability}"
                )

    return output, variability_flags


def _accuracy_gates(summary_rows):
    gate_rows = []
    inconsistencies = []
    for row in summary_rows:
        accuracy = float(row["validation_accuracy_pct"])
        baseline_accuracy = float(row["baseline_accuracy_pct"])
        agreement = float(row["prediction_agreement_pct"])
        drop = baseline_accuracy - accuracy

        prediction_pass = agreement >= PREDICTION_THRESHOLD
        accuracy_pass = drop <= ACCURACY_DROP_THRESHOLD_PP

        if row["prediction_status"] != ("pass" if prediction_pass else "fail"):
            inconsistencies.append(
                f"{row['configuration']} batch {row['batch_size']}: "
                f"prediction_status is inconsistent with observed agreement"
            )
        if row["accuracy_status"] != ("pass" if accuracy_pass else "fail"):
            inconsistencies.append(
                f"{row['configuration']} batch {row['batch_size']}: "
                f"accuracy_status is inconsistent with observed accuracy drop"
            )

        gate_rows.append({
            "configuration": row["configuration"],
            "batch_size": int(row["batch_size"]),
            "accuracy_pct": accuracy,
            "baseline_accuracy_pct": baseline_accuracy,
            "accuracy_drop_pp": drop,
            "agreement_pct": agreement,
            "prediction_pass": prediction_pass,
            "accuracy_pass": accuracy_pass,
        })
    return gate_rows, inconsistencies


def _write_report(recomputed, speedups, variability_flags, gate_rows, inconsistencies):
    measured_count = sum(row["sample_count"] for row in recomputed)
    speedup_lookup = {
        (row["configuration"], row["batch_size"]): row
        for row in speedups
    }

    lines = [
        "# Final Benchmark Independent Validation",
        "",
        "## Scope and Method",
        "",
        "This validator reads only `results/final_benchmark_raw.csv` and "
        "`results/final_benchmark_summary.csv`. It does not load the model, rerun "
        "training, or modify benchmark/model/checkpoint files.",
        "",
        "- Raw replay count: 500 expected per configuration/batch.",
        "- Mean latency: arithmetic mean of replay latencies.",
        "- P50/P95: percentile of replay latencies; P95 uses NumPy linear percentile.",
        "- Throughput: `batch_size * 1000 / mean_latency_ms`.",
        "- Run variability: standard deviation of the five independent run means.",
        "- Performance-variability test: candidate and baseline run means are considered "
        "unresolved when their absolute difference is at most the sum of their run-level "
        "standard deviations.",
        "- Accuracy gate: validation accuracy drop from FP32 baseline <= 0.2 percentage points.",
        "- Prediction gate: >= 99.9% agreement with the FP32 eager NCHW baseline.",
        "",
        "## Independent Recalculation",
        "",
        f"- Recalculated replay observations: {measured_count}",
        f"- Expected configuration/batch groups: {len(CONFIGURATIONS) * len(BATCH_SIZES)}",
        "- Memory peak: each run peak is read from raw rows; summary peak is the mean of "
        "the independent-run peaks.",
        "",
        "| Configuration | Batch | Samples | Mean ms | Median ms | P95 ms | "
        "Throughput img/s | Run-mean latency std ms | Run-throughput std img/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in recomputed:
        if row["latency_mean_ms"] is None:
            continue
        lines.append(
            f"| {row['configuration']} | {row['batch_size']} | {row['sample_count']} | "
            f"{row['latency_mean_ms']:.3f} | {row['latency_median_ms']:.3f} | "
            f"{row['latency_p95_ms']:.3f} | "
            f"{row['throughput_formula_images_per_sec']:.1f} | "
            f"{row['run_mean_latency_std_ms']:.3f} | "
            f"{row['run_mean_throughput_std']:.1f} |"
        )

    lines.extend([
        "",
        "## Speedups and Variability",
        "",
        "| Configuration | Batch | Latency speedup | Throughput speedup | "
        "Latency variability | Throughput variability |",
        "|---|---:|---:|---:|---|---|",
    ])
    for row in speedups:
        lines.append(
            f"| {row['configuration']} | {row['batch_size']} | "
            f"{row['latency_speedup']:.2f}x | {row['throughput_speedup']:.2f}x | "
            f"{row['latency_variability_flag']} | "
            f"{row['throughput_variability_flag']} |"
        )

    lines.extend([
        "",
        "## Accuracy and Prediction Gates",
        "",
        "| Configuration | Batch | Validation accuracy | Accuracy drop | "
        "FP32 prediction agreement | Accuracy gate | Prediction gate |",
        "|---|---:|---:|---:|---:|---|---|",
    ])
    for row in gate_rows:
        lines.append(
            f"| {row['configuration']} | {row['batch_size']} | "
            f"{row['accuracy_pct']:.3f}% | {row['accuracy_drop_pp']:.3f} pp | "
            f"{row['agreement_pct']:.2f}% | "
            f"{'PASS' if row['accuracy_pass'] else 'FAIL'} | "
            f"{'PASS' if row['prediction_pass'] else 'FAIL'} |"
        )

    unresolved = [row for row in speedups if row["latency_variability_flag"] == "not resolved at 1-sigma run variability"]
    lines.extend([
        "",
        "## Variability Flags",
        "",
        f"- Differences unresolved against FP32 baseline: {len(unresolved)}.",
    ])
    if unresolved:
        for row in unresolved:
            lines.append(
                f"- {row['configuration']} batch {row['batch_size']}: "
                "latency difference overlaps one-sigma run variability."
            )
    else:
        lines.append("- No latency differences were unresolved by run variability.")

    lines.extend([
        "",
        "## Inconsistency Findings",
        "",
    ])
    if inconsistencies:
        lines.extend(f"- {item}" for item in inconsistencies)
    else:
        lines.append("- No discrepancies found in sample counts or recalculated summary fields.")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    raw_rows = _read_csv(RAW_PATH)
    summary_rows = _read_csv(SUMMARY_PATH)

    recomputed, inconsistencies = _format_recomputed_summary(raw_rows, summary_rows)
    speedups, _ = _speedup_and_variability(recomputed)
    gate_rows, gate_inconsistencies = _accuracy_gates(summary_rows)
    inconsistencies.extend(gate_inconsistencies)

    _write_report(
        recomputed,
        speedups,
        [],
        gate_rows,
        inconsistencies,
    )

    print(f"Validated {len(raw_rows)} raw replay observations.")
    print(f"Validated {len(speedups)} configuration/batch speedups.")
    print(f"Inconsistencies: {len(inconsistencies)}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()

# Independently recalculates summary statistics, speedups, variability flags, and accuracy gates from final benchmark raw CSVs.
