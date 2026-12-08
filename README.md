# QC Interpreter Agent
Whole exome sequencing (WES) captures protein-coding regions of the human genome, and whole genome sequencing (WGS) captures the entire genome including non-coding regions. Both are widely used in disease research and clinical genomics, but raw sequencing data must pass rigorous quality checks before any biological conclusions can be drawn.
This agent is a LangGraph-based agentic workflow that parses sequencing Quality Control (QC) metrics and uses a LLM to generate plain-English summaries for non-computational research collaborators. Currently, it supports Illumina 30x coverage Whole Genome Sequencing (WGS) data alignment assessed using Alfred — an efficient and versatile BAM (Binary Alignment Map) alignment QC tool, preferred for large WGS data due to faster processing times. Support for Whole Exome Sequencing (WES) data assessed using Picard — a comprehensive BAM alignment QC tool, better suited to the sparser coverage of exome data — is planned for the near future.
## Purpose
In genomics research, QC reports summarize technical metrics (mapping rates, duplication rates, coverage depth) that are essential for bioinformaticians but opaque to bench scientists and clinicians. This agent bridges that gap by interpreting QC outputs and producing clear, actionable summaries in order to keep scientific discussions focused on biology rather than the pipeline.
WES and WGS have different quality expectations, and the `--assay` parameter routes the sample down an assay-specific branch with its own QC tool, thresholds, metric list, and LLM glossary (`wgs` → Alfred, `wes` → Picard).
## Architecture
Seven LangGraph nodes, branching on assay type:
```
                ┌→ [parse_alfred] → [evaluate_qc_wgs] ┐
[route_assay] ──┤                                     ├→ [llm_summary] → [format_report]
                └→ [parse_picard] → [evaluate_qc_wes] ┘
```
1. **route_assay** — Validates the requested assay type and checks that an input was provided, then writes it to the shared "state" for downstream processing.
2. **parse_alfred** — Reads the Alfred summary TXT file (plain or gzipped) into a flat set of metrics.
3. **parse_picard** — Placeholder for Picard WES input. Not yet implemented; running with `--assay wes` currently raises an error.
4. **evaluate_qc_wgs** — Selects genome QC metrics and evaluates them against WGS thresholds to flag any issues.
5. **evaluate_qc_wes** — Selects exome QC metrics and evaluates them against capture-aware WES thresholds to flag any issues.
6. **llm_summary** — Sends structured metrics and assay-specific glossary to the LLM with a bioinformatics-aware prompt to generate a plain-English interpretation.
7. **format_report** — Assembles a clean, human-readable report combining raw metrics and the LLM summary.

The workflow diagram can also be generated directly from the compiled graph as Mermaid:
```bash
python qc_agent.py --diagram > docs/workflow.mmd
```
## Setup
Clone this repository using instructions found here [GitHub Docs: Cloning a Repository](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository). 
Within your user interface of choice, load required Python packages. Python 3.10 or newer is required.
```bash
pip install -r requirements.txt
```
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
Note that the sample ID and QC metrics are sent to the selected LLM provider as part of the prompt.
## Usage
```bash
# Basic usage (uses gemini-2.5-flash and WGS thresholds by default)
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt.gz
# Specify assay explicitly
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --assay wgs
# Save report to file (.md gives a Markdown report with an embedded workflow diagram)
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --output report.txt
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --output report.md
# Use a different model
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --model gemini-2.5-flash
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --model gpt-4o --provider openai
python qc_agent.py --input SAMPLE-NAME.alfred.qc.summary.txt --model claude-3-5-sonnet-20241022 --provider anthropic
```
`--assay` Accepts `wgs` (default) for the WGS thresholds, or `wes` for WES, case insensitive. WES requires Picard input, which is not yet supported.
`--provider` defaults to `google_genai`, so always pass `--provider` when using a non-Gemini model.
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
## Example Output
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

## Extensions (future work)
- ~~Support `.txt` input files from Alfred.~~
- ~~Process WGS samples~~
- ~~Markdown report output to improve visual appeal~~
- Batch processing across multiple samples.
- ~~Mermaid workflow diagram to visually document workflow steps and data processing.~~
- Email notification integration.
- RAG over past Alfred QC outputs to contextualize current sample against cohort.
- Node to support Picard QC metrics from WES