# QC Interpreter Agent for Alfred and Picard BAM Alignment Statistics
# Reva S
# 07-Jun-2026
#
# DESCRIPTION
# QC Tools:
# - Alfred is an efficient and versatile BAM alignment QC tool. Preferred for large WGS data, 
#   due to faster processing times.
# - Picard is a comprehensive BAM alignment QC tool. Preferred for WES data, which tends to be 
#   sparse and requires rigorous assessment.
# Input: Either Picard or Alfred BAM alignment QC output file from Illumina whole exome 
# (WES) or whole genome (WGS) sequencing on human data respectively.
# - Accepted Formats:
#    - For Alfred, the tool accepts the TXT file (`SAMPLE-NAME.alfred.qc.summary.txt`). JSON (`*.json.gz`, 
#      `*.json`) was previously supported by the tool, but this input is now defunct.
#    - For Picard, the tool accepts the ** file, which can be produced using the ** tool.
# Assay type can be selected as `wes` or `wgs` and is selected using --assay. It determines the QC tool 
# parsed (`wes` → Picard, `wgs` → Alfred), the threshold set, which metrics are reported, and the 
# interpretation context given to the LLM.
# Cohort comparison is optional and is selected using --cohort-dir, which points to a directory of Alfred 
# `*.summary.txt` files (subdirectories included). The sample's MedianCoverage and DuplicateFraction are 
# compared against the cohort as histograms and percentiles, which are added to the report and passed to 
# the LLM as context. The cohort does not change the PASS/WARN/FAIL verdict. WGS cohort is supported; 
# WES cohort is to be built.
# Agent uses free Gemini LLM by default but can be configured to use other LLM providers supported by LangChain 
# (OpenAI, Anthropic etc.).
# Output: Report including PASS/WARN/FAIL status and plain English summary. With --cohort-dir, the report 
# also includes a cohort context section, and histograms (PNG) are saved next to --output and embedded in 
# Markdown reports.
# Usage:
#   python qc_agent.py --input sample_qc.alfred.qc.summary.txt
#   python qc_agent.py --input sample_qc.alfred.qc.summary.txt --assay wgs
#   python qc_agent.py --input sample_qc.alfred.qc.summary.txt --output report.md
#   python qc_agent.py --input sample_qc.alfred.qc.summary.txt --cohort-dir cohort/ --output reports/report.md
#   python qc_agent.py --input sample_qc.alfred.qc.summary.txt --model gemini-2.5-flash
#   python qc_agent.py --input sample_qc.alfred.qc.summary.txt --model claude-3-5-sonnet-20241022 --provider anthropic
#   python qc_agent.py --input sample_qc.alfred.qc.summary.txt --model gpt-4o --provider openai
#   python qc_agent.py --diagram > docs/workflow.mmd
# ---------
# load requirements
import gzip
import re
import argparse
import statistics
from pathlib import Path
from functools import lru_cache
from typing import TypedDict
import matplotlib
import math
matplotlib.use("Agg")  # save plots to file without a display window (e.g. on HPC)
import matplotlib.pyplot as plt
from langgraph.graph import StateGraph, END
from langchain.chat_models import init_chat_model
# STATE
class QCState(TypedDict):
    input_path: str          # Path to QC input file
    raw_input: dict          # Raw QC metrics loaded from file
    parsed_metrics: dict     # Structured QC metrics
    llm_summary: str         # Natural language LLM output
    pass_fail: str           # "PASS", "WARN", or "FAIL" status
    output_report: str       # Final report
    model_name: str          # LLM model name   
    model_provider: str      # LLM provider
    assay_type: str          # "wes" or "wgs"
    cohort_dir: str          # Optional directory of cohort QC files
    output_path: str         # Optional report path; cohort plots are saved alongside
    cohort_stats: dict       # Cohort comparison results
# ---------------------------------------------------------------------------
# ASSAY CONFIGURATION
# Each assay defines its own QC tool, threshold set and LLM prompt glossary. Fraction metrics are 0-1.
# ---------------------------------------------------------------------------
# QC Metric thresholds calibrated for 30x Illumina WES on human data.
WES_QC_THRESHOLDS = {
    "MappedFraction":    {"warn_low": 0.75, "fail_low": 0.50},    # alignment quality
    "DuplicateFraction": {"warn_high": 0.35, "fail_high": 0.50},  # library complexity
    "MedianMAPQ":        {"warn_low": 30,   "fail_low": 20},      # mapping confidence
    "FractionInBed":     {"warn_low": 0.70, "fail_low": 0.35},    # on-target rate
    "EnrichmentOverBed": {"warn_low": 2.0,  "fail_low": 0.9},     # capture efficiency
    "MedianCoverage":    {"warn_low": 15.0, "fail_low": 5.0}      # depth over targets
}
# QC Metric thresholds calibrated for 30x Illumina WGS on human data.
WGS_QC_THRESHOLDS = {
    "MappedFraction":    {"warn_low": 0.75, "fail_low": 0.50},
    "DuplicateFraction": {"warn_high": 0.20, "fail_high": 0.30},
    "MedianMAPQ":        {"warn_low": 30,   "fail_low": 20},
    "MedianCoverage":    {"warn_low": 25.0, "fail_low": 15.0},
    "SDCoverage":        {"warn_high": 10.0, "fail_high": 15.0}
}
# Metrics reported as context; excluded from PASS/WARN/FAIL calculations.
WES_INFO_ONLY = {"Mapped", "DuplicateMarked", "SDCoverage",
                 "MedianInsertSize"}
WGS_INFO_ONLY = {"Mapped", "DuplicateMarked", "MedianInsertSize"}
# Order of metrics in report.
WES_METRIC_FIELDS = [
    "Mapped", "MappedFraction", "DuplicateMarked", "DuplicateFraction",
    "MedianMAPQ", "FractionInBed", "MedianCoverage", "SDCoverage",
    "EnrichmentOverBed", "MedianInsertSize"
]
WGS_METRIC_FIELDS = [
    "Mapped", "MappedFraction", "DuplicateMarked", "DuplicateFraction",
    "MedianMAPQ", "MedianCoverage", "SDCoverage", "MedianInsertSize"
]
# Metrics glossary.
WES_GLOSSARY = """- MappedFraction: fraction of reads that aligned to the human reference genome.
- DuplicateFraction: fraction of reads that are PCR duplicates (higher = worse library complexity).
- MedianMAPQ: median mapping quality score (higher = reads mapped more confidently).
- FractionInBed: fraction of reads landing on exome target regions (on-target rate).
- EnrichmentOverBed: fold enrichment of target (exon) regions over background genome.
- MedianCoverage: median read depth across targeted exome regions.
- SDCoverage: variability in coverage depth across targets (INFO only, not thresholded).
- MedianInsertSize: median DNA fragment size in base pairs.
- Mapped: total number of mapped reads (INFO only).
- DuplicateMarked: total number of duplicate reads (INFO only)."""
WGS_GLOSSARY = """- MappedFraction: fraction of reads that aligned to the human reference genome
- DuplicateFraction: fraction of reads that are PCR duplicates (higher = worse library complexity; PCR-free genome libraries are normally very low)
- MedianMAPQ: median mapping quality score (higher = reads mapped more confidently)
- MedianCoverage: median read depth across the whole genome (not a captured subset)
- SDCoverage: variability in read depth genome-wide. Higher = patchier, less uniform coverage, with more regions sequenced too shallowly to call variants reliably
- MedianInsertSize: median DNA fragment size in base pairs.
- Mapped: total number of mapped reads (INFO only).
- DuplicateMarked: total number of duplicate reads (INFO only).
Note: there is no capture or enrichment step in whole genome sequencing, so on-target and enrichment metrics do not apply and are not reported."""
ASSAY_CONFIG = {
    "wes": {
        "label": "Whole Exome Sequencing (WES)",
        "tool": "Picard",
        "description": ("This is whole exome sequencing (WES) data from a human sample "
                        "sequenced on Illumina with 30x target coverage."),
        "thresholds": WES_QC_THRESHOLDS,
        "info_only": WES_INFO_ONLY,
        "fields": WES_METRIC_FIELDS,
        "glossary": WES_GLOSSARY
    },
    "wgs": {
        "label": "Whole Genome Sequencing (WGS)",
        "tool": "Alfred",
        "description": ("This is whole genome sequencing (WGS) data from a human sample "
                        "sequenced on Illumina at approximately 30x genome-wide coverage. "
                        "There is no capture or target enrichment step."),
        "thresholds": WGS_QC_THRESHOLDS,
        "info_only": WGS_INFO_ONLY,
        "fields": WGS_METRIC_FIELDS,
        "glossary": WGS_GLOSSARY
    },
}
# ---------------------------------------------------------------------------
# COHORT CONFIGURATION
# Each cohort metric is compared against the cohort found in --cohort-dir. Cohort results are 
# context only; they are shown in the report and passed to the LLM, but do not change the 
# PASS/WARN/FAIL verdict.
# ---------------------------------------------------------------------------
# Metrics compared against the cohort.
COHORT_METRICS = ["MedianCoverage", "DuplicateFraction"]
# Minimum number of cohort samples with a value before a metric is compared.
MIN_COHORT_SIZE = 5
# Plot colours.
COHORT_COLOUR = "#d1d5db"       # cohort histogram fill (light grey)
COHORT_EDGE_COLOUR = "#ffffff"  # thin white outline so adjacent narrow bars stay distinct
SAMPLE_COLOUR = "#dc2626"       # sample marker (red)
THRESHOLD_COLOUR = "#a1a3a6"    # WARN and FAIL threshold lines (grey)
# Threshold keys → (level, comparison) for plot legends.
THRESHOLD_LABELS = {
    "warn_low":  ("WARN", "<"),
    "warn_high": ("WARN", ">"),
    "fail_low":  ("FAIL", "<"),
    "fail_high": ("FAIL", ">"),
}
# Threshold line style per level: WARN dotted, FAIL solid.
THRESHOLD_LINESTYLES = {"WARN": "--", "FAIL": "-"}
# Threshold line width (WARN and FAIL).
THRESHOLD_LINEWIDTH = 1
# Plot settings per metric:
#   bin_width – fixed histogram bin width
#   x_range   – fixed x-axis limits; if omitted, the axis fits the cohort and the sample
#   fmt       – number format for plot legend labels and report text; if omitted, general format (:g)
PLOT_SETTINGS = {
    "MedianCoverage":    {"bin_width": 5.0},
    "DuplicateFraction": {"bin_width": 0.05, "x_range": (0.0, 1.0), "fmt": ".2f"}
}
# Cohort plot size in inches (width, height). Smaller figures make the text larger relative to the plot.
PLOT_FIGSIZE = (4, 2.5)
# Display width of each cohort plot in Markdown reports, so two fit side by side.
PLOT_DISPLAY_WIDTH = "48%"
# Cohort plot font sizes in points.
PLOT_FONT_SIZES = {"title": 8, "label": 7, "ticks": 6, "legend": 6}
# ---------------------------------------------------------------------------
# INPUT FORMAT CONFIGURATION
# Alfred QC metrics are read from the summary text file: one header row of metric
# names and one data row of values. Alfred's column headers match the canonical 
# metric names used in ASSAY_CONFIG, so the parse node returns a flat dict keyed 
# by header and the evaluate nodes select the fields they need.
# ---------------------------------------------------------------------------
# Text tokens that mean "no value".
NULL_TOKENS = {"", "NA", "N/A", "NAN", "NONE", "NULL", ".", "-"}
# function to open plain or gzip-compressed input
def _open_maybe_gzip(path: str):
    """
    Detects gzip by magic bytes rather than by file extension, so mislabelled
    or renamed file is handled appropriately.
    """
    with open(path, "rb") as fh:
        is_gzip = fh.read(2) == b"\x1f\x8b"
    opener = gzip.open if is_gzip else open
    return opener(path, "rt", encoding="utf-8")
# function to convert a text field to a number
def _coerce_value(text):
    """
    Returns int, float, or None. Non-numeric strings (e.g. MedianReadLength '151:151')
    pass through unchanged.
    """
    s = str(text).strip()
    if s.upper() in NULL_TOKENS:
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s
# function to parse Alfred QC summary text into a flat dict of metrics
def parse_qc_text(text: str) -> dict:
    """
    Expects Alfred's summary layout: a header row of metric names followed by a data
    row of values, tab- or whitespace-separated. Only the first data row is read.
    'Sample' is stored as sample_id; all other columns are kept under their Alfred names.
    """
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Input text file is empty.")
    if lines[0].lstrip()[:1] in ("{", "["):
        raise ValueError("Alfred JSON input is no longer supported. Supply the TXT summary "
                         "(SAMPLE-NAME.alfred.qc.summary.txt) instead.")
    rows = [ln.split("\t") if "\t" in ln else ln.split() for ln in lines]
    header = [c.strip() for c in rows[0]]
    if "Sample" not in header or len(rows) < 2 or len(rows[1]) != len(header):
        raise ValueError(
            "Could not recognise Alfred QC summary text. Expected a header row starting "
            "with 'Sample' and one data row with the same number of columns."
        )
    metrics = {}
    for key, value in zip(header, rows[1]):
        if key == "Sample":
            metrics["sample_id"] = value.strip()
        else:
            metrics[key] = _coerce_value(value)
    return metrics
# function to load QC text; can handle gzip-compressed input
def load_qc_text(path: str) -> dict:
    """Reads the Alfred `*.txt` summary (optionally gzipped) and returns a flat dict of metrics."""
    with _open_maybe_gzip(path) as fh:
        return parse_qc_text(fh.read())
# function to load all Alfred QC summaries in a cohort directory
def load_cohort(cohort_dir: str) -> list:
    """
    Finds all `*.summary.txt` files in the cohort directory, subdirectories included, and
    parses each with load_qc_text. Unreadable files are reported and skipped, so one bad
    file does not stop the report.
    """
    cohort = []
    for path in sorted(Path(cohort_dir).rglob("*.summary.txt")):
        if not path.is_file():
            continue
        try:
            cohort.append(load_qc_text(str(path)))
        except (ValueError, OSError, UnicodeDecodeError) as exc:
            print(f"Skipping cohort file {path}: {exc}")
    return cohort
# function to check a value is a number
def _is_number(value) -> bool:
    """
    Returns True for int or float; False for None, strings and bools (bool is a
    subclass of int, so it is excluded explicitly).
    """
    return isinstance(value, (int, float)) and not isinstance(value, bool)
# function to evaluate metrics against thresholds
def evaluate_metrics(parsed_metrics: dict,
                     thresholds: dict = None,
                     info_only: set = None) -> dict:
    """
    Evaluates each metric against the supplied threshold set.
    Returns {metric_name: {"value": ..., "status": "PASS"|"WARN"|"FAIL"|"INFO"|"MISSING"}}.
    INFO-only metrics are passed through without evaluation.
    Metrics present in the threshold set but null in the input are marked MISSING and treated 
    as WARN. Metrics absent from the threshold set are not considered.
    Defaults to WGS configuration.
    """
    thresholds_map = WGS_QC_THRESHOLDS if thresholds is None else thresholds
    info_set = WGS_INFO_ONLY if info_only is None else info_only
    results = {}
    for metric, value in parsed_metrics.items():
        if metric in ("sample_id", "assay_type"):
            continue
        if metric in info_set:
            results[metric] = {"value": value, "status": "INFO"}
            continue
        if metric not in thresholds_map:
            continue
        if value is None:
            results[metric] = {"value": None, "status": "MISSING"}
            continue
        t = thresholds_map[metric]
        status = "PASS"
        if "fail_low" in t and value < t["fail_low"]:
            status = "FAIL"
        elif "warn_low" in t and value < t["warn_low"]:
            status = "WARN"
        elif "fail_high" in t and value > t["fail_high"]:
            status = "FAIL"
        elif "warn_high" in t and value > t["warn_high"]:
            status = "WARN"
        results[metric] = {"value": value, "status": status}
    return results
# determine overall pass-fail status for sample
def overall_pass_fail(evaluated: dict) -> str:
    """
    Rolls up per-metric statuses into a single sample-level verdict.
    Any FAIL → FAIL. Any WARN or MISSING (with no FAIL) → WARN. Otherwise → PASS.
    INFO metrics are excluded from rollup.
    """
    statuses = {v["status"] for v in evaluated.values()}
    if "FAIL" in statuses:
        return "FAIL"
    elif "WARN" in statuses or "MISSING" in statuses:
        return "WARN"
    else:
        return "PASS"
# function to build fixed-width histogram bin edges
def _bin_edges(values: list, sample_value, bin_width: float, x_range: tuple = None) -> list:
    """
    Returns bin edges spaced bin_width apart. With x_range, edges span the fixed range.
    Otherwise edges start and end on whole multiples of bin_width just beyond the lowest
    and highest of the cohort values and the sample value.
    """
    if x_range is not None:
        lo, hi = x_range
    else:
        lo = math.floor(min(min(values), sample_value) / bin_width) * bin_width
        hi = math.ceil(max(max(values), sample_value) / bin_width) * bin_width
        if hi <= lo:
            hi = lo + bin_width
    n_bins = max(1, round((hi - lo) / bin_width))
    return [lo + i * bin_width for i in range(n_bins + 1)]
# function to plot cohort distribution of a metric, with the sample and thresholds marked
def plot_cohort_metric(metric: str, values: list, sample_value, thresholds: dict,
                       cohort_label: str, out_path: Path) -> None:
    """
    Plots the cohort as a light grey histogram, the sample as a red line, and the
    thresholds as grey lines (WARN dashed, FAIL solid). Bin width, x range and label
    number format are set per metric in PLOT_SETTINGS; figure size and font sizes are
    set by PLOT_FIGSIZE and PLOT_FONT_SIZES. Saves to out_path.
    """
    settings = PLOT_SETTINGS.get(metric, {})
    fmt = settings.get("fmt", "g")
    x_range = settings.get("x_range")
    bin_width = settings.get("bin_width")
    bins = _bin_edges(values, sample_value, bin_width, x_range) if bin_width else "auto"
    fig, ax = plt.subplots(figsize=PLOT_FIGSIZE)
    ax.hist(values, bins=bins, color=COHORT_COLOUR, edgecolor=COHORT_EDGE_COLOUR,
            linewidth=0.5, label=f"Cohort (n={len(values)})")
    for key, (level, op) in THRESHOLD_LABELS.items():
        if key in thresholds:
            ax.axvline(thresholds[key], color=THRESHOLD_COLOUR,
                       linestyle=THRESHOLD_LINESTYLES[level], linewidth=THRESHOLD_LINEWIDTH,
                       label=f"{level} ({op}{thresholds[key]:{fmt}})")
    ax.axvline(sample_value, color=SAMPLE_COLOUR, linewidth=2,
               label=f"This sample ({sample_value:{fmt}})")
    if x_range is not None:
        ax.set_xlim(*x_range)
    ax.set_title(f"{metric} — {cohort_label}", fontsize=PLOT_FONT_SIZES["title"])
    ax.set_xlabel(metric, fontsize=PLOT_FONT_SIZES["label"])
    ax.set_ylabel("Number of samples", fontsize=PLOT_FONT_SIZES["label"])
    ax.tick_params(labelsize=PLOT_FONT_SIZES["ticks"])
    ax.legend(frameon=False, fontsize=PLOT_FONT_SIZES["legend"])
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
# function to describe a cohort metric in one line, for the report and LLM prompt
def _cohort_line(metric: str, s: dict, round_values: bool = True) -> str:
    """
    Returns the cohort comparison for a metric, or the reason the comparison was skipped.
    round_values=True (reports) uses the metric's format from PLOT_SETTINGS;
    round_values=False (LLM prompt) uses the general format (:g).
    """
    if s.get("note"):
        return f"{metric}: {s['note']}"
    fmt = PLOT_SETTINGS.get(metric, {}).get("fmt", "g") if round_values else "g"
    return (f"{metric}: {s['value']:{fmt}} — higher than {s['pct_below']:.0f}% of {s['n']} "
            f"cohort samples (cohort median {s['median']:{fmt}})")
# NODE 1 — ASSAY ROUTER
def route_assay(state: QCState) -> QCState:
    """
    Validates the requested assay type and writes it back to state. Runs first, as the
    assay selects the parse node (WES → Picard, WGS → Alfred), the evaluate node and
    the cohort node.
    A pre-loaded raw_input (no input_path) is passed straight through, which keeps the
    graph usable programmatically and in tests.
    """
    if not state.get("input_path") and not state.get("raw_input"):
        raise ValueError("Either input_path or raw_input must be provided.")
    assay = (state.get("assay_type") or "wgs").strip().lower()
    if assay not in ASSAY_CONFIG:
        valid = ", ".join(sorted(ASSAY_CONFIG))
        raise ValueError(f"Unknown assay type '{assay}'. Valid values: {valid}")
    return {**state, "assay_type": assay}
def assay_branch(state: QCState) -> str:
    """Conditional-edge selector: returns the assay key."""
    return state["assay_type"]
# NODE 2a — PICARD PARSE (WES)
def parse_picard_input(state: QCState) -> QCState:
    """Deserialise Picard output into state["raw_input"]."""
    if not state.get("input_path"):
        return state
    raise NotImplementedError("Picard input is not supported yet. "
                              "For an Alfred summary, use --assay wgs.")
# NODE 2b — ALFRED PARSE (WGS)
def parse_alfred_input(state: QCState) -> QCState:
    """Deserialise Alfred text output into state["raw_input"]."""
    if not state.get("input_path"):
        return state
    return {**state, "raw_input": load_qc_text(state["input_path"])}
def _evaluate_qc(state: QCState, assay: str) -> QCState:
    """
    Shared field-selection and threshold-evaluation logic, parameterised by assay
    type. Operates on the already-deserialised state["raw_input"].
    """
    raw = state["raw_input"]
    cfg = ASSAY_CONFIG[assay]
    metrics = {"sample_id": raw.get("sample_id") or "Unknown Sample"}
    for field in cfg["fields"]:
        metrics[field] = raw.get(field)
    evaluated = evaluate_metrics(metrics, cfg["thresholds"], cfg["info_only"])
    verdict = overall_pass_fail(evaluated)
    metrics["evaluated"] = evaluated
    metrics["overall_status"] = verdict
    metrics["assay_type"] = assay
    metrics["assay_label"] = cfg["label"]
    metrics["qc_tool"] = cfg["tool"]
    return {**state, "parsed_metrics": metrics, "pass_fail": verdict}
# NODE 3a — WES EVALUATE
def evaluate_qc_wes(state: QCState) -> QCState:
    """Select exome QC metrics and compare them against the WES thresholds."""
    return _evaluate_qc(state, "wes")
# NODE 3b — WGS EVALUATE
def evaluate_qc_wgs(state: QCState) -> QCState:
    """Select whole-genome QC metrics and compare them against the WGS thresholds."""
    return _evaluate_qc(state, "wgs")
def cohort_branch(state: QCState) -> str:
    """Conditional-edge selector: returns "cohort" if --cohort-dir was given, otherwise "skip"."""
    return "cohort" if state.get("cohort_dir") else "skip"
# NODE 4a — WES COHORT
def evaluate_cohort_wes(state: QCState) -> QCState:
    """Compare exome QC metrics against a WES cohort. To be built."""
    raise NotImplementedError("WES cohort comparison is not supported yet.")
# NODE 4b — WGS COHORT
def evaluate_cohort_wgs(state: QCState) -> QCState:
    """
    Compare the sample's COHORT_METRICS against the WGS cohort in state["cohort_dir"].
    Histograms are saved next to the report if an output path is given. Context only;
    the PASS/WARN/FAIL verdict is not changed.
    """
    metrics = state["parsed_metrics"]
    thresholds = ASSAY_CONFIG["wgs"]["thresholds"]
    cohort = load_cohort(state["cohort_dir"])
    plot_dir = Path(state["output_path"]).parent if state.get("output_path") else None
    if plot_dir is not None:
        plot_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^\w.-]", "_", str(metrics["sample_id"]))  # sample ID safe for filenames
    results = {}
    for metric in COHORT_METRICS:
        value = metrics.get(metric)
        values = [r[metric] for r in cohort if _is_number(r.get(metric))]
        if not _is_number(value):
            results[metric] = {"note": "sample value not available; cohort comparison skipped"}
            continue
        if len(values) < MIN_COHORT_SIZE:
            results[metric] = {"note": f"only {len(values)} cohort samples have a value "
                                       f"(minimum {MIN_COHORT_SIZE}); cohort comparison skipped"}
            continue
        stats = {
            "value": value,
            "n": len(values),
            "median": statistics.median(values),
            "pct_below": 100 * sum(v < value for v in values) / len(values),
            "plot": None,
        }
        if plot_dir is not None:
            plot_path = plot_dir / f"{safe_id}.{metric}.png"
            plot_cohort_metric(metric, values, value, thresholds.get(metric, {}),
                               "WGS cohort", plot_path)
            stats["plot"] = str(plot_path)
        results[metric] = stats
    cohort_stats = {"cohort_dir": state["cohort_dir"], "n_files": len(cohort), "metrics": results}
    return {**state, "cohort_stats": cohort_stats}
# NODE 5
# function: generate QC summary in natural language
def generate_llm_summary(state: QCState) -> QCState:
    """Use an LLM to generate a plain-English QC summary."""
    # init_chat_model selects the correct LangChain integration based on model/provider.
    # The appropriate API key must be set as an environment variable:
    #   OpenAI:    OPENAI_API_KEY
    #   Anthropic: ANTHROPIC_API_KEY
    #   Google:    GOOGLE_API_KEY
    llm = init_chat_model(
        model=state["model_name"],
        model_provider=state.get("model_provider") or None,
        temperature=0.3,
        max_tokens=1500,
    )
    metrics = state["parsed_metrics"]
    evaluated = metrics["evaluated"]
    cfg = ASSAY_CONFIG[state.get("assay_type", "wgs")]
    # Build readable metric block for prompt
    metric_lines = []
    for metric, result in evaluated.items():
        value = result["value"]
        status = result["status"]
        if value is not None:
            metric_lines.append(f"  - {metric}: {value} [{status}]")
        else:
            metric_lines.append(f"  - {metric}: Not available [{status}]")
    # Build cohort block for prompt (only if cohort comparison ran)
    cohort_stats = state.get("cohort_stats")
    cohort_block, cohort_ask = "", ""
    if cohort_stats:
        cohort_lines = [f"  - {_cohort_line(m, s, round_values=False)}" for m, s in cohort_stats["metrics"].items()]
        cohort_block = ("Cohort Context (for comparison only; the Overall Status above is final "
                        "and must not be changed):\n" + "\n".join(cohort_lines) + "\n")
        cohort_ask = "- One sentence on how this sample compares with the cohort\n"
    prompt = f"""You are a senior bioinformatician reviewing sequencing QC metrics for a research collaborator 
who is an expert biologist but has no computational background. Your job is to explain whether 
this sample passed quality control and what the results mean for their downstream analysis.
Be concise, clear, and avoid jargon. If there are issues, explain what they mean biologically 
and whether the analysis can still proceed. Do not mention specific software tools or pipeline steps.
{cfg['description']}
Sample ID: {metrics['sample_id']}
Assay: {cfg['label']}
Overall Status: {metrics['overall_status']}
QC Metrics (status: PASS/WARN/FAIL/INFO/MISSING):
{chr(10).join(metric_lines)}
{cohort_block}Metric notes:
{cfg['glossary']}
Please write a short plain prose response (no numbered lists, no bullet points) covering:
- A 2-3 sentence summary of the overall sample quality
- Whether downstream analysis (e.g. variant calling) can proceed
- Any recommended actions if there are issues
{cohort_ask}Keep the total response under 120 words.
"""
    response = llm.invoke(prompt)
    content = response.content
    if isinstance(content, str):
        summary = content
    else:
        # Newer Gemini versions return a list of content blocks; keep only the text
        summary = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
            if not isinstance(block, dict) or block.get("type") == "text"
        )
    summary = summary.strip()
    return {**state, "llm_summary": summary}
# NODE 6
# function: combine QC metrics & LLM summary into a clean human-readable report
def format_report(state: QCState) -> QCState:
    """Assemble the final human-readable QC report as text."""
    metrics = state["parsed_metrics"]
    evaluated = metrics["evaluated"]
    status_emoji = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(state["pass_fail"], "")
    # Build metrics table with per-metric status indicators
    metric_lines = []
    for metric, result in evaluated.items():
        value = result["value"]
        status = result["status"]
        icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌", "INFO": "ℹ️", "MISSING": "❓"}.get(status, "")
        if value is not None:
            metric_lines.append(f"  {icon} {metric:<22} {value}")
        else:
            metric_lines.append(f"  {icon} {metric:<22} N/A")
    # Build cohort section (only if cohort comparison ran)
    cohort_stats = state.get("cohort_stats")
    cohort_section = ""
    if cohort_stats:
        cohort_lines = [f"  Cohort files found: {cohort_stats['n_files']}"]
        for metric, s in cohort_stats["metrics"].items():
            cohort_lines.append(f"  - {_cohort_line(metric, s)}")
            if s.get("plot"):
                cohort_lines.append(f"    Plot: {s['plot']}")
        cohort_section = "COHORT CONTEXT\n--------------\n" + "\n".join(cohort_lines) + "\n"
    assay_label = metrics.get("assay_label", "Whole Genome Sequencing (WGS)")
    report = f"""
================================================================================
  QC REPORT — {metrics['sample_id']}
  Assay: {assay_label}
  QC tool: {metrics.get('qc_tool', '')}
  Overall Status: {status_emoji} {state['pass_fail']}
================================================================================
METRICS SUMMARY
---------------
{chr(10).join(metric_lines)}
  Legend: ✅ PASS  ⚠️ WARN  ❌ FAIL  ℹ️ INFO (not thresholded)  ❓ MISSING
{cohort_section}BIOLOGICAL INTERPRETATION
-----------------------------------
{state['llm_summary']}
================================================================================
"""
    return {**state, "output_report": report}
# Mermaid node shapes and labels, following the Mermaid docs' flowchart meanings.
NODE_SHAPES = {
    "__start__":           "([Start])",                       # terminal point
    "route_assay":         "{Assay type?}",                   # decision
    "parse_picard":        "[/Read Picard QC/]",              # data input
    "parse_alfred":        "[/Read Alfred QC/]",
    "evaluate_qc_wes":     "[Evaluate WES QC]",               # process
    "evaluate_qc_wgs":     "[Evaluate WGS QC]",
    "evaluate_cohort_wes": "[Evaluate against WES cohort]",
    "evaluate_cohort_wgs": "[Evaluate against WGS cohort]",
    "llm_summary":         "[[LLM summary]]",                 # subprocess
    "format_report":       "[Format report]",
    "__end__":             "([End])",                         # capitalised: lowercase 'end' breaks Mermaid
}
# Decision nodes (diamond shapes). Only edges leaving these nodes are labelled; other
# branches, such as the optional cohort detour, are shown by the arrows alone.
DECISION_NODES = {node for node, shape in NODE_SHAPES.items() if shape.startswith("{")}
# function: render the compiled graph as a Mermaid diagram for Markdown reports
def workflow_mermaid(assay: str | None = None, fenced: bool = True, cohort: bool = False) -> str:
    """
    Render the compiled LangGraph as a Mermaid flowchart. Nodes and edges are read from
    the compiled graph; shapes and labels come from NODE_SHAPES. Classic Mermaid syntax
    is used so older bundled builds (e.g. in browser extensions) can draw it.
    With a known assay, the path that ran is drawn with thick blue arrows and bold,
    blue-tinted boxes; branches not taken are dotted with dashed, unfilled boxes.
    cohort=True means the cohort comparison ran, so the direct evaluate → LLM summary
    edge is dotted; otherwise the cohort node and its edges are dotted. Only edges
    leaving decision nodes (DECISION_NODES) are labelled.
    With no assay (e.g. --diagram), every node and edge uses one neutral style.
    Tinted fills leave text colour to the theme, and mid-tone lines and borders
    read on both light and dark pages.
    fenced=True wraps the diagram in a Markdown `## Workflow` section; fenced=False
    returns the bare diagram, e.g. for a .mmd file.
    """
    try:
        g = build_graph().get_graph()
    except Exception as exc:
        if not fenced:
            raise
        return f"\n## Workflow\n\n_Diagram unavailable: {type(exc).__name__}: {exc}_\n"
    # Nodes on branches that did not run: the other assay's nodes, and the cohort node if not used.
    skipped = set()
    if assay in ASSAY_CONFIG:
        for a, cfg in ASSAY_CONFIG.items():
            if a != assay:
                skipped |= {f"parse_{cfg['tool'].lower()}", f"evaluate_qc_{a}", f"evaluate_cohort_{a}"}
        if not cohort:
            skipped.add(f"evaluate_cohort_{assay}")
    lines = ["flowchart TD"]
    for node_id in g.nodes:
        lines.append(f"    {node_id}{NODE_SHAPES.get(node_id, f'[{node_id}]')}")
    # linkStyle targets edges by position, so record each edge's index as it is written.
    path_links, skipped_links = [], []
    for i, edge in enumerate(g.edges):
        label = f"|{str(edge.data).upper()}|" if edge.data and edge.source in DECISION_NODES else ""
        # Direct evaluate → LLM summary arrow; not taken when the cohort comparison ran.
        is_cohort_skip = edge.source.startswith("evaluate_qc_") and edge.target == "llm_summary"
        if assay not in ASSAY_CONFIG:
            arrow = "-->"
        elif edge.source in skipped or edge.target in skipped or (cohort and is_cohort_skip):
            arrow = "-.->"
            skipped_links.append(str(i))
        else:
            arrow = "==>"
            path_links.append(str(i))
        lines.append(f"    {edge.source} {arrow}{label} {edge.target}")
    # Blue (#3b82f6) marks the path that ran; slate (#64748b) is neutral or skipped.
    lines.append("    classDef default fill:#64748b,fill-opacity:0.08,stroke:#64748b,stroke-width:1px;")
    if assay in ASSAY_CONFIG:
        ran = [n for n in g.nodes if n not in skipped]
        not_ran = [n for n in g.nodes if n in skipped]
        lines += [
            "    classDef ran fill:#3b82f6,fill-opacity:0.15,stroke:#3b82f6,stroke-width:2px,font-weight:bold;",
            "    classDef skipped fill-opacity:0,stroke:#64748b,stroke-width:1px,stroke-dasharray:4 3;",
        ]
        # Empty class or linkStyle lists break Mermaid, so only write the ones in use.
        if ran:
            lines.append(f"    class {','.join(ran)} ran;")
        if not_ran:
            lines.append(f"    class {','.join(not_ran)} skipped;")
        if path_links:
            lines.append(f"    linkStyle {','.join(path_links)} stroke:#3b82f6,stroke-width:3px;")
        if skipped_links:
            lines.append(f"    linkStyle {','.join(skipped_links)} stroke:#64748b,stroke-width:1px;")
    else:
        lines.append("    linkStyle default stroke:#64748b,stroke-width:1.5px;")
    body = "\n".join(lines)
    if not fenced:
        return body
    return f"\n## Workflow\n\n```mermaid\n{body}\n```\n"
# function: assemble Markdown report
def format_report_markdown(state: QCState) -> str:
    """
    Markdown report. Uses a table so alignment survives proportional fonts,
    and embeds the cohort plots (if any) and the workflow diagram.
    """
    metrics = state["parsed_metrics"]
    evaluated = metrics["evaluated"]
    icons = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌", "INFO": "ℹ️", "MISSING": "❓"}
    rows = []
    for metric, result in evaluated.items():
        value = result["value"]
        shown = value if value is not None else "N/A"
        rows.append(f"| {icons.get(result['status'], '')} | {metric} | {shown} | {result['status']} |")
    # Build cohort section (only if cohort comparison ran); plots sit next to the report, so link by filename
    cohort_stats = state.get("cohort_stats")
    cohort_section = ""
    if cohort_stats:
        cohort_lines = [f"Cohort files found: {cohort_stats['n_files']}", ""]
        images = []
        for metric, s in cohort_stats["metrics"].items():
            cohort_lines.append(f"- {_cohort_line(metric, s)}")
            if s.get("plot"):
                images.append(f'<img src="{Path(s["plot"]).name}" alt="{metric} cohort distribution" '
                              f'width="{PLOT_DISPLAY_WIDTH}">')
        cohort_section = ("## Cohort Context\n" + "\n".join(cohort_lines) + "\n\n"
                          + "\n\n".join(images) + ("\n\n" if images else ""))
    return f"""# QC Report — {metrics['sample_id']}
**Assay:** {metrics.get('assay_label', '')}  
**QC tool:** {metrics.get('qc_tool', '')}  
**Overall Status:** {icons.get(state['pass_fail'], '')} {state['pass_fail']}
## Metrics Summary
|  | Metric | Value | Status |
|--|--------|-------|--------|
{chr(10).join(rows)}
Legend: ✅ PASS ⚠️ WARN ❌ FAIL ℹ️ INFO (not thresholded) ❓ MISSING
{cohort_section}## Biological Interpretation
{state['llm_summary']}
{workflow_mermaid(metrics.get('assay_type'), cohort=bool(cohort_stats))}
"""
# function: Build LangGraph
@lru_cache(maxsize=1)
def build_graph():
    """
    route_assay ──┬─→ parse_alfred ──→ evaluate_qc_wgs ─┬─(cohort)→ evaluate_cohort_wgs ─┐
                  │                                     └─(skip)─────────────────────────┤
                  │                                     ┌─(cohort)→ evaluate_cohort_wes ─┤
                  └─→ parse_picard ──→ evaluate_qc_wes ─┴─(skip)─────────────────────────┴─→ llm_summary
                                                                                             → format_report → END
    """
    graph = StateGraph(QCState)
    graph.add_node("route_assay", route_assay)
    graph.add_node("parse_alfred", parse_alfred_input)
    graph.add_node("parse_picard", parse_picard_input)
    graph.add_node("evaluate_qc_wgs", evaluate_qc_wgs)
    graph.add_node("evaluate_qc_wes", evaluate_qc_wes)
    graph.add_node("evaluate_cohort_wgs", evaluate_cohort_wgs)
    graph.add_node("evaluate_cohort_wes", evaluate_cohort_wes)
    graph.add_node("llm_summary", generate_llm_summary)
    graph.add_node("format_report", format_report)
    graph.set_entry_point("route_assay")
    graph.add_conditional_edges(
        "route_assay",
        assay_branch,
        {"wgs": "parse_alfred", "wes": "parse_picard"},
    )
    graph.add_edge("parse_alfred", "evaluate_qc_wgs")
    graph.add_edge("parse_picard", "evaluate_qc_wes")
    graph.add_conditional_edges(
        "evaluate_qc_wgs",
        cohort_branch,
        {"cohort": "evaluate_cohort_wgs", "skip": "llm_summary"},
    )
    graph.add_conditional_edges(
        "evaluate_qc_wes",
        cohort_branch,
        {"cohort": "evaluate_cohort_wes", "skip": "llm_summary"},
    )
    graph.add_edge("evaluate_cohort_wgs", "llm_summary")
    graph.add_edge("evaluate_cohort_wes", "llm_summary")
    graph.add_edge("llm_summary", "format_report")
    graph.add_edge("format_report", END)
    return graph.compile()
# Main function
def main():
    parser = argparse.ArgumentParser(description="LangGraph QC Interpreter Agent")
    parser.add_argument("--input", help="Path to QC file: Picard output for WES, "
                                        "Alfred summary (.txt, .txt.gz) for WGS")
    parser.add_argument("--output", default=None, help="Optional path to save report")
    parser.add_argument("--model", default="gemini-2.5-flash", help="LLM model name (default: gemini-2.5-flash)")
    parser.add_argument("--provider", default="google_genai",
                        help="LLM provider: openai, anthropic, google_genai, etc. "
                             "Optional — init_chat_model infers from model name if not set.")
    parser.add_argument("--assay", default="wgs", choices=["wes", "wgs"], type=str.lower,
                        help="Assay type, selects QC tool (wes: Picard, wgs: Alfred), "
                             "threshold set and interpretation context (default: wgs)")
    parser.add_argument("--cohort-dir", default=None,
                        help="Optional directory of *.summary.txt files (subdirectories included) "
                             "to compare the sample against. Plots are saved next to --output "
                             "(WGS only for now)")
    parser.add_argument("--diagram", action="store_true",
                        help="Print the workflow graph as a Mermaid diagram and exit")
    args = parser.parse_args()
    # Mermaid diagram is generated from compiled graph.
    if args.diagram:
        print(workflow_mermaid(fenced=False))
        return
    if not args.input:
        parser.error("--input is required unless --diagram is given")
    # Check cohort directory exists before running the graph.
    if args.cohort_dir and not Path(args.cohort_dir).is_dir():
        parser.error(f"--cohort-dir is not a directory: {args.cohort_dir}")
    graph = build_graph()
    result = graph.invoke({
        "input_path": args.input,
        "model_name": args.model,
        "model_provider": args.provider,
        "assay_type": args.assay,
        "cohort_dir": args.cohort_dir,
        "output_path": args.output,
    })
    print(result["output_report"])
    if args.output:
        if args.output.lower().endswith((".md", ".markdown")):
            text = format_report_markdown(result)
        else:
            text = result["output_report"]
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Report saved to {args.output}")
if __name__ == "__main__":
    main()