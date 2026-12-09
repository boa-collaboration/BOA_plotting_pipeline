# BOA_plotting_pipeline

Parameter sweep and plotting tooling for [BOA Constrictor](https://github.com/boa-collaboration/boa-constrictor).
Credit to [https://github.com/ajbyrnes/LossBench/](https://github.com/ajbyrnes/LossBench/tree/main) for the examples and motivation as well as Claude for much of the formatting and test files. 
## Files

| File | Purpose |
|------|---------|
| `boa_runner.py` | Subprocess wrapper around BOA's `main.py`. Runs experiments and parses stdout into metrics. |
| `boa_sweep.py` | Sweep orchestration. Loops over parameter values, calls `boa_runner`, saves results to JSON. |
| `boa_plot.py` | Assembles plot panels into a figure from a results list. |
| `plot_library.py` | Individual plot function definitions. Add a new function here to add a new panel. |
| `test_boa_sweep.py` | Unit tests for all of the above. |
| `conftest.py` | Empty — tells pytest to add this directory to `sys.path`. |

## Configuration

Configure paths via CLI flags (`--base-experiment`, `--dataset`, `--results-file`, `--output-plot`, `--plot-data-path`, `--dataset-label`) or environment variables:

```bash
export BOA_BASE_EXPERIMENT="your_experiment_name"   # template YAML — must already exist
export BOA_DATASET_PATH="/path/to/data.bin"         # optional override of YAML file_path
export BOA_RESULTS_FILE="sweep_results.json"        # stable default so --resume and --plot-only work
```

## Install

```bash
python3 -m pip install -r requirements.txt
```

## Usage

Run from inside the `boa-constrictor` directory with the venv active.

```bash
# Sweep chunks_count without retraining (compress/decompress only):
python3 BOA_plotting_pipeline/boa_sweep.py --param chunks_count --values 100 250 500 1000 --compress-only

# Sweep model depth (retrains for each value):
python3 BOA_plotting_pipeline/boa_sweep.py --param num_layers --values 1 2 4 6

# Replot existing results without re-running anything:
python3 BOA_plotting_pipeline/boa_sweep.py --param chunks_count --plot-only --results-file sweep_results.json

# Re-run everything from scratch ignoring saved results:
python3 BOA_plotting_pipeline/boa_sweep.py --param num_layers --values 1 2 4 6 --no-resume
```

## Adding a new plot

1. Add a function to `plot_library.py` with signature `def my_plot(ax, sweep_results, param_name)`
2. Add it to the relevant `PLOTS_*` list (or `PLOTS_DEFAULT`) at the bottom of `plot_library.py`
3. Done — the grid resizes automatically

## Tests

```bash
python3 -m pytest BOA_plotting_pipeline/test_boa_sweep.py -v
```

No GPU or BOA installation required — all subprocess calls are mocked.


## v2 changes
Three modes now available!
Mode 1 compares two or more experiments across several parameters. Provide a `runs.json` file produced by BOA v2 (see `runs.sample.json` for an example):
```bash
python3 BOA_plotting_pipeline/boa_sweep.py \
    --compare-experiments \
    --runs-json /path/to/runs.json \
    --compare-params ratio_excl_model decompress_mbps test_bpp
```
Mode 2 sweeps a single parameter across entries or GPU runs taken from `runs.json`:
```bash
python3 BOA_plotting_pipeline/boa_sweep.py \
    --runs-json /path/to/runs.json \
    --param streams
```
Mode 3 keeps the previous live-sweep functionality of BOA since this is not deprecated and may still be useful:
```bash
python3 BOA_plotting_pipeline/boa_sweep.py \
    --param chunks_count --values 100 250 500 --compress-only
```
