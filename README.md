# QC Interpreter Agent
Whole exome sequencing (WES) captures protein-coding regions of the human genome, and whole genome sequencing (WGS) captures the entire genome including non-coding regions. Both are widely used in disease research and clinical genomics, but raw sequencing data must pass rigorous quality checks before any biological conclusions can be drawn.

This agent is a LangGraph-based agentic workflow that parses sequencing Quality Control (QC) metrics and uses a LLM to generate plain-English summaries for non-computational research collaborators. Currently, it supports Illumina 30x coverage Whole Genome Sequencing (WGS) data alignment assessed using Alfred — an efficient and versatile BAM (Binary Alignment Map) alignment QC tool, preferred for large WGS data due to faster processing times. Support for Whole Exome Sequencing (WES) data assessed using Picard — a comprehensive BAM alignment QC tool, better suited to the sparser coverage of exome data — is planned for the near future. Optionally, the sample can be compared against a cohort of previous WGS samples. The cohort comparison is added to the report as percentiles and histograms, and the LLM uses it as context.

## Purpose
In genomics research, QC reports summarize technical metrics (mapping rates, duplication rates, coverage depth) that are essential for bioinformaticians but opaque to bench scientists and clinicians. This agent bridges that gap by interpreting QC outputs and producing clear, actionable summaries in order to keep scientific discussions focused on biology rather than the pipeline.

WES and WGS have different quality expectations, and the `--assay` parameter routes the sample down an assay-specific branch with its own QC tool, thresholds, metric list, and LLM glossary (`wgs` → Alfred, `wes` → Picard).

## Architecture
Nine LangGraph nodes, branching on assay type and on whether a cohort was supplied:
```
                ┌→ [parse_alfred] → [evaluate_qc_wgs] ─┬──────────────────────────┐
                │                                      └→ [evaluate_cohort_wgs] ──┤
[route_assay] ──┤                                                                 ├→ [llm_summary] → [format_report]
                │                                      ┌→ [evaluate_cohort_wes] ──┤
                └→ [parse_picard] → [evaluate_qc_wes] ─┴──────────────────────────┘
```
1. **route_assay**: Validates the requested assay type, checks that an input was provided, and writes the assay to the shared "state" for downstream processing.
2. **parse_alfred**: Reads the Alfred summary TXT file (plain or gzipped) into a flat set of metrics.
3. **parse_picard**: Placeholder for Picard WES input. Not yet implemented; running with `--assay wes` currently raises an error.
4. **evaluate_qc_wgs**: Selects genome QC metrics and evaluates them against WGS thresholds to flag any issues.
5. **evaluate_qc_wes**: Selects exome QC metrics and evaluates them against capture-aware WES thresholds to flag any issues.
6. **evaluate_cohort_wgs**: Runs only when `--cohort-dir` is given. Compares the sample's MedianCoverage and DuplicateFraction against the WGS cohort and draws histograms. Context only; it does not change the PASS/WARN/FAIL verdict.
7. **evaluate_cohort_wes**: Placeholder for WES cohort comparison. Not yet implemented.
8. **llm_summary**: Sends structured metrics, the assay-specific glossary and any cohort context to the LLM with a bioinformatics-aware prompt to generate a plain-English interpretation.
9. **format_report**: Assembles a clean, human-readable report combining the metrics, any cohort context and the LLM summary.

The workflow diagram can also be generated directly from the compiled graph as Mermaid:
```bash
python qc_agent.py --diagram > docs/workflow.mmd
```
Markdown reports embed this diagram with the path the sample took highlighted, and branches not taken drawn dotted. Only the assay decision is labelled (WGS/WES); the optional cohort step is shown by the arrows alone.

## Setup
Clone this repository using instructions found here [GitHub Docs: Cloning a Repository](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository).

Within your user interface of choice, load required Python packages. Python 3.10 or newer is required.
```bash
pip install -r requirements.txt
```
Gemini support is installed by default. To use OpenAI or Anthropic, uncomment the matching line in `requirements.txt` before installing, or install it directly (e.g. `pip install langchain-openai`).

The agent uses Google Gemini by default since it offers a free tier through Google AI Studio, but parameters can be adjusted to specify other LLMs supported by LangChain (OpenAI, Anthropic etc.). Set the selected API key as an environment variable:
```bash
# Google Gemini (default, free tier)
export GOOGLE_API_KEY="your-key-here"        # get from aistudio.google.com
# OpenAI
export OPENAI_API_KEY="your-key-here"        # get from platform.openai.com
# Anthropic
export ANTHROPIC_API_KEY="your-key-here"     # get from console.anthropic.com
```
On Windows (PowerShell):
```powershell
$env:GOOGLE_API_KEY = "your-key-here"
```
Note that the sample ID, QC metrics and any cohort summary statistics are sent to the selected LLM provider as part of the prompt.

## Usage
```bash
# Basic usage (uses gemini-2.5-flash and WGS thresholds by default)
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt.gz
# Specify assay explicitly
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --assay wgs
# Save report to file (.md gives a Markdown report with an embedded workflow diagram and any cohort plots)
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --output report.txt
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --output report.md
# Compare against a cohort (plots are saved next to the report)
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --cohort-dir cohort/ --output reports/report.md
# Use a different model
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --model gemini-2.5-flash
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --model gpt-4o --provider openai
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --model claude-3-5-sonnet-20241022 --provider anthropic
```
`--assay` Accepts `wgs` (default) for the WGS thresholds, or `wes` for WES, case insensitive. WES requires Picard input, which is not yet supported.

`--provider` defaults to `google_genai`, so always pass `--provider` when using a non-Gemini model.

`--cohort-dir` Optional. Points to a directory of Alfred `*.summary.txt` files to compare the sample against. Currently WGS only. Cohort plots are only saved when `--output` is also given.

## Input Format
Generate the input file by running Alfred. For WGS, omit `-b` since there are no capture targets, then extract the summary metrics:
```bash
alfred qc -r ref.fa -o qc.tsv.gz sample.bam
zgrep ^ME qc.tsv.gz | cut -f 2- > SAMPLE-NAME.alfred.qc.summary.txt
```
The agent takes in the Alfred summary TXT file (`SAMPLE-NAME.alfred.qc.summary.txt`), either plain or gzipped. Gzip is detected from the file contents rather than the extension. Alfred JSON input (`.json.gz`, `.json`) was previously supported, but is now defunct.

The file is tab-separated, with one header row of metric names followed by one data row of values. Only the first data row is read, and columns not used by the selected assay are ignored. Example (trimmed; Alfred outputs many more columns):
```
Sample	Library	Mapped	MappedFraction	DuplicateMarked	DuplicateFraction	MedianMAPQ	MedianCoverage	SDCoverage	MedianInsertSize
SAMPLE_004_low_coverage	SAMPLE_004_low_coverage	812000000	0.982	64960000	0.08	60	22.4	8.6	412
```
A `Sample` column is required and is used as the sample ID. All other fields are optional. Values of `NA`, `N/A`, `.`, `-` or blank are treated as missing, and any missing thresholded metric is reported as MISSING and contributes a WARN.

## QC Thresholds
Thresholds are calibrated for 30x Illumina human data and selected by `--assay`. Fraction metrics are 0–1.

**WGS**
| Metric | WARN | FAIL |
|--------|------|------|
| MappedFraction | <0.75 | <0.50 |
| DuplicateFraction | >0.20 | >0.30 |
| MedianMAPQ | <30 | <20 |
| MedianCoverage | <25x | <15x |
| SDCoverage | >10x | >15x |

**WES** (defined for the planned Picard branch)
| Metric | WARN | FAIL |
|--------|------|------|
| MappedFraction | <0.75 | <0.50 |
| DuplicateFraction | >0.35 | >0.50 |
| MedianMAPQ | <30 | <20 |
| FractionInBed | <0.70 | <0.35 |
| EnrichmentOverBed | <2.0 | <0.9 |
| MedianCoverage | <15x | <5x |

The following metrics are reported as context only and do not affect the verdict: `Mapped`, `DuplicateMarked`, `MedianInsertSize`. `SDCoverage` is context-only in WES mode but thresholded in WGS mode.

## Cohort Comparison
With `--cohort-dir`, the sample is compared against a cohort of previous WGS samples:
- All `*.summary.txt` files in the directory, including subdirectories, are read in the same format as the input. Unreadable files are reported and skipped.
- **MedianCoverage** and **DuplicateFraction** are compared. For each one, the report shows the percentage of cohort samples the sample is higher than, and the cohort median.
- At least 5 cohort samples must have a value for a metric, otherwise that comparison is skipped and the report says why.
- The cohort is context only. It is passed to the LLM but **does not change the PASS/WARN/FAIL verdict**.

When `--output` is given, a histogram is saved for each metric next to the report as `<sample_id>.<metric>.png`. Each plot shows the cohort as a light grey histogram, the sample as a red line, WARN thresholds as dashed grey lines and FAIL thresholds as solid grey lines. Markdown reports embed the plots stacked, one per line; text reports list their file paths.

| Metric | Bin width | X-axis | Label format |
|--------|-----------|--------|--------------|
| MedianCoverage | 5x | Fits the cohort and sample | As recorded |
| DuplicateFraction | 0.05 | Fixed, 0 to 1 | 2 decimals |

DuplicateFraction is shown to 2 decimals in the plots and report text. The LLM receives the unrounded values.

### Customising plots
Plot settings are in the `COHORT CONFIGURATION` block of `qc_agent.py`:

| Setting | Controls |
|---------|----------|
| `COHORT_METRICS` | Which metrics are compared |
| `MIN_COHORT_SIZE` | Minimum cohort samples needed per metric (default 5) |
| `PLOT_SETTINGS` | Per-metric bin width (`bin_width`), fixed x-axis range (`x_range`) and number format (`fmt`) |
| `PLOT_FIGSIZE` | Figure size in inches |
| `PLOT_FONT_SIZES` | Title, axis label, tick and legend font sizes |
| `PLOT_DISPLAY_WIDTH` | Width of each plot in Markdown reports (default 60%) |
| `COHORT_COLOUR`, `COHORT_EDGE_COLOUR`, `SAMPLE_COLOUR`, `THRESHOLD_COLOUR` | Colours |
| `THRESHOLD_LINESTYLES`, `THRESHOLD_LINEWIDTH` | WARN/FAIL line style and width |

## Example Output
Decimal values in the metrics table are rounded to 4 significant digits (whole-number counts are shown in full). PASS/WARN/FAIL is calculated from the unrounded values, and the LLM receives the unrounded values.
```
================================================================================
  QC REPORT — SAMPLE_004_low_coverage
  Assay: Whole Genome Sequencing (WGS)
  QC tool: Alfred
  Overall Status: ⚠️ WARN
================================================================================
METRICS SUMMARY
---------------
  ℹ️ Mapped                 812000000
  ✅ MappedFraction         0.982
  ℹ️ DuplicateMarked        64960000
  ✅ DuplicateFraction      0.08
  ✅ MedianMAPQ             60
  ⚠️ MedianCoverage         22.4
  ✅ SDCoverage             8.6
  ℹ️ MedianInsertSize       412
  Legend: ✅ PASS  ⚠️ WARN  ❌ FAIL  ℹ️ INFO (not thresholded)  ❓ MISSING
BIOLOGICAL INTERPRETATION
-----------------------------------
This sample shows strong alignment quality, with 98.2% of reads mapping to
the human genome, low duplication, and even coverage across the genome.
However, the median read depth is 22.4x, below the expected ~30x, so some
regions were sequenced more shallowly than intended. Variant calling can
proceed, but sensitivity for detecting variants, particularly heterozygous
ones, may be reduced. Consider additional sequencing to top up coverage if
high sensitivity is needed.
================================================================================
```
With `--cohort-dir`, a cohort section is added before the interpretation, and the interpretation includes a sentence comparing the sample with the cohort:
```
COHORT CONTEXT
--------------
  Cohort files found: 40
  - MedianCoverage: 22.4 — higher than 5% of 40 cohort samples (cohort median 31.2)
    Plot: reports/SAMPLE_004_low_coverage.MedianCoverage.png
  - DuplicateFraction: 0.08 — higher than 55% of 40 cohort samples (cohort median 0.07)
    Plot: reports/SAMPLE_004_low_coverage.DuplicateFraction.png
```

## Extensions (future work)
- ~~Support `.txt` input files from Alfred.~~
- ~~Process WGS samples~~
- ~~Markdown report output to improve visual appeal~~
- ~~Mermaid workflow diagram to visually document workflow steps and data processing.~~
- ~~RAG over past Alfred QC outputs to contextualize current sample against cohort.~~ Replaced by direct cohort comparison, since statistics over structured QC metrics give the same context more simply and precisely than retrieval.
- Batch processing across multiple samples.
- Email notification integration.
- WES cohort comparison.
- Node to support Picard QC metrics from WES