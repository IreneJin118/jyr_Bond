"""Draw figures from the measured single-GPU benchmark results."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import EngFormatter, MaxNLocator, PercentFormatter


CASES = {
    "A_baseline": ("A  Original layout · reuse off", "#64748b"),
    "B_ptree": ("B  PTree layout only", "#7886a7"),
    "C_processor": ("C  Prefix KV reuse only", "#4886b0"),
    "D_combined": ("D  PTree + prefix KV reuse", "#177f75"),
    "E_overlap": ("E  D + CPU/GPU overlap", "#cc6952"),
    "F_columns": ("F  Column reorder + prefix KV reuse", "#7465a1"),
}
METHODS_NOTE = "PTree groups rows and reorders fields within each group. Prefix KV reuse shares cached prefixes across reviews."
SECONDS = "end_to_end_seconds"
STAGES = [
    ("SQL candidate read", "#cbd5e1"),
    ("Organizer", "#efbf66"),
    ("CPU preparation outside execute", "#9f91ba"),
    ("Host execute window", "#3e8f9f"),
    ("SQL write and filter", "#ee9683"),
    ("Other elapsed time", "#e5e7eb"),
]


def value(run, field):
    return float(run[field]) if run.get(field) else math.nan


def middle(runs, field):
    numeric = [value(run, field) for run in runs]
    valid = [item for item in numeric if math.isfinite(item)]
    return median(valid) if valid else math.nan


def representative(runs):
    center = middle(runs, SECONDS)
    return min(runs, key=lambda row: abs(value(row, SECONDS) - center))


def groups_by_size(path):
    groups = defaultdict(lambda: defaultdict(list))
    with path.open(newline="", encoding="utf-8") as stream:
        for run in csv.DictReader(stream):
            groups[int(run["size"])][run["case"]].append(run)
    if not groups:
        raise ValueError(f"No measured runs in {path}")
    return dict(sorted(groups.items()))


def case_style(case):
    return CASES.get(case, (case, "#7d92a8"))


def ordered_cases(groups):
    return [case for case in (*CASES, *sorted(groups.keys() - CASES.keys())) if case in groups]


def configure_axis(axis, groups, xlabel, *, grid=True):
    axis.set_yticks(range(len(groups)), [case_style(case)[0] for case in groups])
    axis.invert_yaxis()
    axis.set_xlabel(xlabel)
    axis.tick_params(axis="both", length=0, pad=6)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#c4ced6")
    if grid:
        axis.grid(axis="x", color="#e5ebf0")
        axis.set_axisbelow(True)


def finish(figure, target, title, context, note, *, bottom=0.10):
    figure.suptitle(title, x=0.035, y=0.97, ha="left", fontsize=18, fontweight="bold")
    figure.text(0.036, 0.91, context, color="#566779", fontsize=10)
    figure.text(0.036, 0.025, note, color="#566779", fontsize=9, va="bottom")
    figure.tight_layout(rect=(0.025, bottom, 0.99, 0.87))
    for extension in ("png", "svg"):
        figure.savefig(target.with_suffix(f".{extension}"), dpi=180, facecolor="white")
    plt.close(figure)


def axes_for(groups, *, rows=1, height=5.6):
    return plt.subplots(rows, len(groups), squeeze=False, figsize=(max(8.0, 6.5 * len(groups)), height))


def plot_runtime(groups, output, context):
    figure, axes = axes_for(groups)
    for axis, (size, cases) in zip(axes[0], groups.items(), strict=True):
        order = ordered_cases(cases)
        maximum = max(value(run, SECONDS) for runs in cases.values() for run in runs)
        axis.set_title(f"{size:,} reviews", loc="left", fontweight="bold", pad=13)
        for position, case in enumerate(order):
            color = case_style(case)[1]
            runs = cases[case]
            seconds = middle(runs, SECONDS)
            axis.barh(position, seconds, height=0.65, color=color, alpha=0.80)
            for index, run in enumerate(runs):
                offset = (index + 0.5) / len(runs) - 0.5
                axis.plot(value(run, SECONDS), position + offset * 0.36, "o",
                          color="#182735", markerfacecolor="white", markersize=4, markeredgewidth=0.9, zorder=3)
            axis.text(seconds + maximum * 0.025, position - 0.17, f"{seconds:.2f} s",
                      va="center", fontsize=9, color="#1f3447")
        configure_axis(axis, order, "DuckDB query wall time (s)")
        axis.set_xlim(0, maximum * 1.20)
    finish(figure, output / "local_end_to_end", "End-to-end query time", context,
           "Bars are medians. Dots are timed repetitions. A–D and F run serially.\n" + METHODS_NOTE)


def elapsed_parts(run):
    prepare = value(run, "prepare_seconds")
    overlap = min(prepare, value(run, "overlap_seconds"))
    measured = [
        value(run, "candidate_select_seconds"),
        value(run, "organization_seconds"),
        prepare - overlap,
        value(run, "execute_seconds"),
        value(run, "database_output_seconds"),
    ]
    return [*measured, max(0.0, value(run, SECONDS) - sum(measured))]


def plot_breakdown(groups, output, context):
    figure, axes = axes_for(groups, height=6.2)
    for axis, (size, cases) in zip(axes[0], groups.items(), strict=True):
        order = ordered_cases(cases)
        axis.set_title(f"{size:,} reviews", loc="left", fontweight="bold", pad=13)
        for position, case in enumerate(order):
            left = 0.0
            for duration, (_, color) in zip(elapsed_parts(representative(cases[case])), STAGES, strict=True):
                axis.barh(position, duration, left=left, color=color, height=0.65)
                left += duration
        configure_axis(axis, order, "DuckDB query wall time (s)")
    figure.legend(handles=[Patch(color=color, label=label) for label, color in STAGES],
                  loc="lower center", bbox_to_anchor=(0.5, 0.087), ncol=3, frameon=False, fontsize=9)
    finish(figure, output / "local_breakdown", "Where query time goes", context,
           "One run nearest each median. CPU time overlapping execute is included in the host execute segment.\n"
           + METHODS_NOTE,
           bottom=0.21)


def plot_quality(groups, output, context):
    figure, axes = axes_for(groups, rows=2, height=8.5)
    for (work, quality), (size, cases) in zip(zip(*axes), groups.items(), strict=True):
        order = ordered_cases(cases)
        work.set_title(f"{size:,} reviews  ·  Prefill work", loc="left", fontweight="bold", pad=12)
        quality.set_title("Classification quality", loc="left", fontweight="bold", pad=12)
        total = max(middle(runs, "prefill_tokens") for runs in cases.values())
        for position, case in enumerate(order):
            runs = cases[case]
            color = case_style(case)[1]
            computed = middle(runs, "prefill_tokens")
            work.barh(position, computed, height=0.62, color=color, alpha=0.85)
            work.text(computed + total * 0.018, position, f"{computed:,.0f}", va="center", fontsize=9)

            accuracy, macro_f1 = (middle(runs, field) for field in ("accuracy", "macro_f1"))
            if math.isfinite(accuracy):
                quality.plot(accuracy, position - 0.15, "o", color=color, markersize=7)
                quality.text(accuracy + 0.018, position - 0.15, f"{accuracy:.1%}", color=color, va="center", fontsize=8)
            if math.isfinite(macro_f1):
                quality.plot(macro_f1, position + 0.15, "D", color=color, markerfacecolor="white", markersize=6)
                quality.text(macro_f1 + 0.018, position + 0.15, f"{macro_f1:.1%}", color=color, va="center", fontsize=8)
        configure_axis(work, order, "Prefill tokens actually computed")
        configure_axis(quality, order, "Score against source labels")
        work.set_xlim(0, total * 1.22)
        work.xaxis.set_major_locator(MaxNLocator(5))
        work.xaxis.set_major_formatter(EngFormatter(sep=""))
        quality.set_xlim(0, 1.16)
        quality.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        quality.xaxis.set_major_formatter(PercentFormatter(1.0))
    finish(figure, output / "local_work_and_quality", "Compute work and classification quality", context,
           "Medians across repetitions. Filled circles show accuracy. Open diamonds show macro F1.\n" + METHODS_NOTE,
           bottom=0.08)


def plot_timeline(groups, results, output, context):
    eligible = [size for size, cases in groups.items() if "D_combined" in cases and "E_overlap" in cases]
    if not eligible:
        return
    size = eligible[-1]
    colors = ("#9f91ba", "#3e8f9f")
    samples = []
    for case in ("D_combined", "E_overlap"):
        run = representative(groups[size][case])
        filename = f"{size}_{case}_{run['repetition']}.json.gz"
        with gzip.open(results / "raw" / filename, "rt", encoding="utf-8") as stream:
            partitions = json.load(stream)["partitions"][:8]
        if not partitions:
            return
        samples.append((run, partitions))
    full_range = max(partitions[-1]["execute_finished"] for _, partitions in samples)
    detail = all(len(parts) > 1 for _, parts in samples)
    if detail:
        axes_width = (3.2, 1.2)
        zoom_range = max(parts[1]["prepare_finished"] - parts[1]["prepare_started"] for _, parts in samples) * 1000
    else:
        axes_width = (1.0,)
    figure, axes = plt.subplots(2, len(axes_width), squeeze=False, figsize=(11.7, 5.25),
                               gridspec_kw={"width_ratios": axes_width})

    def draw_lanes(axis, partitions, start_offset=0.0, timescale=1.0, show_numbers=False):
        for lane, (phase, color) in enumerate(zip(("prepare", "execute"), colors, strict=True)):
            spans = []
            for index, partition in enumerate(partitions):
                start = (partition[f"{phase}_started"] - start_offset) * timescale
                duration = (partition[f"{phase}_finished"] - partition[f"{phase}_started"]) * timescale
                spans.append((start, max(0.0, duration)))
                if show_numbers and duration > full_range * 0.027:
                    axis.text(start + duration / 2, lane + 0.29, str(index + 1), ha="center", va="center",
                              color="white", fontsize=8, fontweight="bold")
            axis.broken_barh(spans, (lane, 0.58), color=color, zorder=1)
            for start, duration in spans:
                axis.vlines(start + duration, lane, lane + 0.58, color="white", linewidth=0.8, zorder=2)
        axis.set_ylim(1.67, -0.08)
        axis.set_yticks((0.29, 1.29))
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#c4ced6")
        axis.tick_params(axis="both", length=0, pad=5)
        axis.grid(axis="x", color="#e5ebf0")
        axis.set_axisbelow(True)

    for row, ((run, parts), (axis, *zoom_axes)) in enumerate(zip(samples, axes, strict=True)):
        draw_lanes(axis, parts, show_numbers=True)
        overlap_ms = value(run, "overlap_seconds") * 1000
        method = (CASES["D_combined"][0] + " (serial)", CASES["E_overlap"][0])[row]
        axis.set_title(f"{method}  ·  {overlap_ms:.1f} ms overlap over full run", loc="left", fontsize=11)
        axis.set_yticklabels(("CPU preparation", "Host execute"))
        axis.set_xlim(0, full_range * 1.02)
        if detail:
            zoom = zoom_axes[0]
            draw_lanes(zoom, parts[:2], start_offset=parts[1]["prepare_started"], timescale=1000)
            zoom.set_title("Detail around preparation 2", loc="left", fontsize=10)
            zoom.set_yticklabels([])
            zoom.set_xlim(-zoom_range * 0.23, zoom_range * 1.23)
            zoom.xaxis.set_major_locator(MaxNLocator(4))
            zoom.axvline(0, color="#405468", alpha=0.5, linestyle="dotted", linewidth=0.9, zorder=3)
    axes[-1, 0].set_xlabel("Time since scheduler start (s)")
    if detail:
        axes[-1, 1].set_xlabel("Time since preparation 2 began (ms)")
    note = "Up to eight partitions shown. Execute is the host window around Processor.execute().\n" + METHODS_NOTE
    finish(figure, output / "local_scheduler_timeline", f"Scheduler timeline for {size:,} reviews", context, note)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Directory containing runs.csv and raw reports")
    parser.add_argument("--output", type=Path, help="Figure directory (default RESULTS/figures)")
    args = parser.parse_args()
    out = args.output or args.results / "figures"
    out.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": "#223447",
                         "axes.labelcolor": "#293b4b", "xtick.color": "#465d73", "ytick.color": "#293b4b",
                         "svg.fonttype": "none"})
    environment = json.loads((args.results / "environment.json").read_text(encoding="utf-8"))
    model = environment.get("model_id") or environment.get("model_name") or environment.get("model")
    if not model:
        model = environment.get("model_path")
    if isinstance(model, dict):
        model = model.get("name") or model.get("path")
    checkpoint = Path(str(model)).name if model else None
    if checkpoint == "jyr_bond_qwen3_4b":
        checkpoint = "Qwen3-4B"
    elif checkpoint == "jyr_bond_real_qwen36":
        checkpoint = "Qwen3-0.6B"
    device = environment.get("gpu_name") or environment.get("gpu") or environment.get("device")
    if isinstance(device, dict):
        device = device.get("name") or device.get("device")
    if not isinstance(device, str) or device.lower().startswith("cuda"):
        device = "RTX 4090"
    device = device.removeprefix("NVIDIA GeForce ")
    context = f"Local Movies measurements  ·  Single {device}  ·  DuckDB"
    if checkpoint:
        context += f"  ·  {checkpoint}"
    groups = groups_by_size(args.results / "runs.csv")
    plot_runtime(groups, out, context)
    plot_breakdown(groups, out, context)
    plot_quality(groups, out, context)
    plot_timeline(groups, args.results, out, context)
    print(out.resolve())


if __name__ == "__main__":
    main()
