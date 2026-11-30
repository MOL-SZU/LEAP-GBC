# LEAP-GBC

**LEAP with Geometry-Guided Batched Completion**

A reproducible implementation of geometry-guided Pareto archive completion. A native PlatEMO evolutionary algorithm supplies a cumulative nondominated archive; a preference-to-decision model is trained once, and geometry-guided batches are evaluated by the true objective functions. Coverage is updated from the evaluated archive. Reference Pareto fronts are used only for offline reporting.

This release contains one algorithm implementation and one execution entry point. Historical controllers, Stage A/B and Phase-1 launchers, test scripts, server transport scripts and duplicate source snapshots are excluded. See [the cleanup record](docs/CLEANUP.md), [reproduction details](docs/REPRODUCIBILITY.md) and [validation record](docs/VALIDATION.md).

## Repository

```text
run_leap_gbc.py       Run, save an EA input, complete it, or run the benchmark
leap/                Geometry, training, local refinement and exact archive merging
matlab/              Native PlatEMO bridge and logged DTLZ/RE definitions
data/                Fixed offline reference fronts and ideal/nadir points
configs/benchmark.json  The 100,000-FE, 75-group / 531-run benchmark matrix
reporting/summarize.py   Offline metrics and a Pareto-front preview for one run
reporting/main_table.py  Paired seed ledger, paper tables and significance tests
RELEASE_MANIFEST.json    SHA-256 checksums of the distributed files
```

## Installation

Use a source checkout and an editable installation so the MATLAB bridge, configuration and reference data remain together:

```bash
git clone https://github.com/MOL-SZU/LEAP-GBC.git
cd LEAP-GBC
python -m pip install -e .
```

Use a source checkout with Python 3.11+ and the NumPy, SciPy, PyTorch and Matplotlib dependencies declared in `pyproject.toml`. The Python workflow was checked on 64-bit Windows with Python 3.11.11, NumPy 1.26.4, SciPy 1.17.1, PyTorch 2.7.1+cu128 (CPU mode) and Matplotlib 3.8.3. A CPU PyTorch build supports completion from a saved EA archive. For GPU completion install a CUDA-enabled PyTorch build compatible with your driver.

| Task | Additional requirements |
|---|---|
| Build tables from per-seed CSVs | Python environment above. No GPU or MATLAB is needed. |
| Complete a saved archive or measure a run with a supplied reference | CPU or CUDA. Fixed RE and three-objective DTLZ reporting references are included. |
| Run native EA search and the full benchmark | MATLAB, its matching MATLAB Engine for Python, and [PlatEMO](https://github.com/BIMK/PlatEMO). The verified PlatEMO checkout calls `unifrnd` during NSGA-II initialization and needs **Statistics and Machine Learning Toolbox**. |
| Generate an uncached DTLZ reporting reference of another dimension | MATLAB Engine and PlatEMO, or supply a fixed reference to the single-run reporter and aggregate its CSVs. |

MATLAB integration checks used R2024b with its matching Engine and PlatEMO commit [e2d58cb](https://github.com/BIMK/PlatEMO/commit/e2d58cb4850acf1af5c48dffb669e86e9a89da9e). Historical timings used an RTX 4090 with PyTorch 2.5.1+cu124. Record the OS, hardware and software versions for new timing comparisons. See [validation details](docs/VALIDATION.md). RE benchmarks and reference data originate from [Tanabe and Ishibuchi](https://github.com/ryojitanabe/reproblems).

For native runs, activate the same Python environment used for LEAP-GBC. Install the Engine distributed with your MATLAB release from its `extern/engines/python` directory (for example, `python -m pip install "/path/to/MATLAB/R2024b/extern/engines/python"`). In MATLAB, `which unifrnd` should resolve the toolbox function. Clone PlatEMO and set the directory containing `platemo.m`:

```bash
export PLATEMO_ROOT=/path/to/PlatEMO/PlatEMO
```

PowerShell equivalent: `$env:PLATEMO_ROOT = 'C:\path\to\PlatEMO\PlatEMO'`.

## Run

Run NSGA-II followed by LEAP-GBC on three-objective DTLZ2:

```bash
python run_leap_gbc.py verify
python run_leap_gbc.py run --problem dtlz2 --n-objectives 3 --algorithm NSGAII --seed 101 --output results/dtlz2_nsga2
python -m reporting.summarize --run results/dtlz2_nsga2
```

Each output directory must be new. Every released problem and objective count uses a default total budget of 100,000 FE: 80,000 for the EA archive and 20,000 for nominal completion. The defaults are population 91, completion batches of 256, AdamW and 14 query threads. RE21 retains population 100 and uses the same 100,000-FE budget. Change `--max-fe`, `--population-size`, `--threads`, `--device` or supply an `ExperimentConfig` JSON with `--config` for a different setting.

To separate MATLAB search from GPU completion:

```bash
python run_leap_gbc.py run --problem dtlz2 --search-only --output results/ea_input
python run_leap_gbc.py complete --input results/ea_input --output results/completed
```

Copy the complete `ea_input` directory to the GPU machine. The inputs include the EA archive, full evaluation history, actual FE count and effective configuration, checked by SHA-256. `complete` trains a new model once on that input and records its checkpoint and training history.

For a pure-EA comparison with the same total budget:

```bash
python run_leap_gbc.py run --problem dtlz2 --ea-only --output results/pure_ea
```

## Formal benchmark

The unified-budget matrix contains DTLZ2 and DTLZ7 at 2–9 objectives and RE21, RE31, RE32, RE34, RE35, RE37, RE41, RE61 and RE91, using NSGA-II, NSGA-III and MOEA/D. Twenty-four groups use seeds 101–120; the remaining 51 use seed 101, for 531 runs. RE91 is the deterministic nominal variant. The CLI accepts these released problem families.

```bash
python run_leap_gbc.py benchmark --output results/benchmark --skip-completed
python run_leap_gbc.py benchmark --ea-only --output results/benchmark --skip-completed
```

For budget sensitivity experiments, `benchmark --max-fe 50000` or `benchmark --max-fe 200000` applies that total budget uniformly to every selected case. Use a different `--output` directory for each budget; each run executes its own complete 80:20 pipeline.

Use `--algorithm NSGAII` to run one backbone. Incomplete output directories are retained for inspection and must be moved aside before retrying. `--skip-completed` skips only completed runs matching the requested identity, total FE budget and checksum.

The 100,000-FE protocol is a new experimental setting. Historical runs used 91,000 FE except RE21 at 100,000 FE; their results and receipts retain those original budgets. The new 531-case matrix must be rerun to obtain results under the uniform budget. Completing a saved EA input honors its archived explicit configuration.

## From benchmark runs to the paper tables

Keep working results under the ignored `results/` directory. Publish the real per-seed ledger with the finalized manuscript tables.

After both methods have finished:

```bash
python -m reporting.main_table --runs results/benchmark --output results/paper_tables
```

This verifies each front against its run receipt, measures the strict front using the same code as the single-run reporter, and writes:

| File | Contents |
|---|---|
| `per_seed.csv` | One row per problem, objective count, EA, seed and method, with matched/actual FE, measurements and available front and metric-protocol hashes. |
| `main_table.csv` | Seed count, median HV, median full-dimensional IGD∞, median strict archive size and mean algorithm seconds for each problem, objective count, EA and method. |
| `main_table.tex` | One wide table per EA. Use `\input{results/paper_tables/main_table.tex}` in a two-column LaTeX manuscript. |
| `paired_tests.csv` | Paired differences, win/tie/loss seed counts, raw and Holm-adjusted p-values for LEAP-GBC versus each baseline. |

The full schedule for LEAP-GBC and Pure EA produces **1,062 method/seed rows** (531 pairs), **150 method summaries** and **225 comparison rows**. Duplicate results, missing seed pairs, inconsistent reference protocols and mixed matched-FE budgets cause an error. Use `--subset` for a balanced subset of scheduled groups/seeds, and `--budget` for a different matched budget. To compare additional methods available in your CSVs, specify their labels, for example `--baselines "Pure EA" "Original Geometry"`.

The same table can be regenerated from the exported measurements:

```bash
python -m reporting.main_table --csv results/paper_tables/per_seed.csv --output results/paper_tables_from_csv
```

`--csv` also accepts multiple `metrics.csv` files from the single-run reporter. This mode trusts the supplied measurements. New exports fingerprint the actual reference front, ideal/nadir, HV reference value and applicable Sobol parameters. Older CSVs without the fingerprint support only a reference-count, normalization-label and estimator check. Verify their settings from the original runs. For RE35, use a fresh study root with the corrected evaluator.

Multi-seed groups use the two-sided exact paired Wilcoxon signed-rank test, dropping zero differences and assigning average ranks to ties after rounding paired differences to 12 decimal places. Holm correction (α = 0.05) applies separately to each quality metric across all tested groups and comparators in the report. `+` / `-` indicate significant signed-rank direction in favor of / against LEAP-GBC, and `=` denotes no significant difference. Higher HV, lower IGD∞ and more strict-front points are positive directions. Single-seed groups are descriptive, with blank p-values. For manuscript significance results, use the full comparison family.

## Output and budget

`fronts.npz` contains `base_x/base_f`, all evaluated `model_x/model_f`, selected `gap_preferences`, and the strict-budget archive `strict_x/strict_f/strict_sources`. Source 0 denotes an EA point and source 1 denotes a model point. `summary.json` records FE, timing, software, input/model hashes and the source manifest. Training, batch and geometry diagnostics are saved separately.

Native generational EAs can finish a batch beyond their nominal 80% quota. As in the frozen experiment, the initial archive uses the nominal EA prefix; completion executes the nominal 20% quota, while the reported strict archive uses only the first `total FE - actual EA FE` model evaluations. The receipt records both matched-budget FE and actual execution FE. Every model evaluation counts, including dominated, duplicate or nonfinite proposals. See [the exact budget and metric definitions](docs/REPRODUCIBILITY.md).

Reference data, logs, trained checkpoints and result figures are never consulted by the search controller. Generated run artifacts are excluded from Git. Historical experiment outputs and manuscript figures are maintained separately from this source release.
