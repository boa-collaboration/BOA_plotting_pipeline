"""
boa_sweep.py — Parameter sweep orchestration for BOA Constrictor

Sweeps a single BOA YAML parameter across a range of values,
running train+compress+decompress (or compress+decompress only)
for each value and collecting metrics into a JSON results file.

This module is intentionally decoupled from plotting — it only
produces the JSON. Pass --plot-only to plot without re-running.

Usage:
    python3 boa_sweep.py --param chunks_count --values 100 250 500 --compress-only
    python3 boa_sweep.py --param num_layers --values 1 2 4 6
    python3 boa_sweep.py --param num_layers --values 1 2 4 6 --plot-only
"""

import copy
import json
import os
import subprocess
import argparse
import tempfile
from typing import Optional


from boa_plot import DATASET_LABEL, plot_sweep
from boa_runner import load_runs_json, extract_metrics_from_run, load_base_config, write_config, set_nested, run_boa



# ── Configuration — override via CLI flags or environment variables ──────────

# Base experiment to use as the config template.
# Must already exist at experiments/<name>/<name>.yaml
BASE_EXPERIMENT = os.environ.get("BOA_BASE_EXPERIMENT", "test_bin_data")

# Dataset for all sweep runs — must be a flat binary file (not ROOT, not HDF5).
# Leave empty to preserve file_path from the base experiment YAML.
DATASET_PATH = os.environ.get("BOA_DATASET_PATH", "")

# Where results are saved between runs — stable default so --resume and --plot-only work.
RESULTS_FILE = os.environ.get("BOA_RESULTS_FILE", "sweep_results.json")

# list of fields we can group/filter by:
SWEEP_FIELDS = {
    "chunks_count",   # kept for backward compat with old log-scrape runs
    "num_layers",
    "d_model",
    "backbone",
    "streams",
    "stream_length",
    "epochs",
}

PARAM_MAP = {
    "num_layers":   ["model",       "num_layers"],
    "d_model":      ["model",       "d_model"],
    "epochs":       ["training",    "epochs"],
    "seq_len":      ["dataloader",  "seq_len"],
    "batch_size":   ["dataloader",  "batch_size"],
    "lr":           ["training",    "lr"],
    "chunks_count": ["compression", "chunks_count"],
    "streams":      ["compression", "streams"],
}

# fields we don't want to compare in json configs
IGNORE_FIELDS = {
    "name", "seed", "params", "ts", "git_commit", "ckpt", "config",
    "host", "gpu", "torch_version", "env", "wall_min",
    "train_mibs", "test_bpb", "ratio",
}

# ── Persistence ───────────────────────────────────────────────────────────────

def save_results(results: list, path: str) -> None:
    """Write results list to JSON. Overwrites the file atomically."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=parent, suffix=".tmp", delete=False, encoding="utf-8"
        ) as f:
            tmp_path = f.name
            json.dump(results, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    print(f"  Results saved → {path}")


def load_results(path: str) -> list:
    """Load existing results JSON, or return empty list if file doesn't exist or is empty."""
    if os.path.exists(path):
        with open(path) as f:
            content = f.read().strip()
            if not content:
                return []
            return json.loads(content)
    return []


# ── Sweep ─────────────────────────────────────────────────────────────────────

def run_sweep(
    param_name: str,
    values: list,
    skip_existing: bool = True,
    compress_only: bool = False,
    base_experiment: Optional[str] = None,
    dataset_path: Optional[str] = None,
    results_file: Optional[str] = None,
    debug: bool = False,
) -> list:
    """Run a parameter sweep and return the full results list.

    For each value in `values`:
      1. Deep-copy the base experiment config.
      2. Override the target parameter.
      3. Write a new experiment YAML.
      4. Run BOA (full pipeline, or compress+decompress only).
      5. Append metrics to the results JSON immediately (crash-safe).

    Args:
        param_name:      Key in PARAM_MAP — the parameter to vary.
        values:          List of values to sweep over.
        skip_existing:   Skip values already present in the results JSON.
                         Set False (--no-resume) to re-run everything.
        compress_only:   If True, use a pre-trained model and only run
                         compress + decompress. Training is skipped entirely.
                         The model_path from the base config is preserved.
                         Use this for chunks_count sweeps where retraining
                         would be wasteful and wrong.
        base_experiment: Override BASE_EXPERIMENT template name.
        dataset_path:    Override DATASET_PATH (if non-empty, replaces file_path).
        results_file:    Override RESULTS_FILE path.
        debug:           Forward debug flag to run_boa().

    Returns:
        Full results list (all params, all runs, including previously saved).
    """
    if param_name not in PARAM_MAP:
        raise ValueError(
            f"Unknown parameter '{param_name}'. "
            f"Valid options: {list(PARAM_MAP.keys())}"
        )

    base_experiment = base_experiment or BASE_EXPERIMENT
    dataset_path = DATASET_PATH if dataset_path is None else dataset_path
    results_file = results_file or RESULTS_FILE
    yaml_keys = PARAM_MAP[param_name]

    print(f"\n{'='*60}")
    print(f"BOA Parameter Sweep: {param_name}")
    print(f"Values:              {values}")
    print(f"Base experiment:     {base_experiment}")
    print(f"Dataset:             {dataset_path or '(from base config)'}")
    print(f"Compress-only:       {compress_only}")
    print(f"{'='*60}")

    base_config = load_base_config(base_experiment)
    if dataset_path:
        base_config["file_path"] = dataset_path

    all_results = load_results(results_file)
    if not skip_existing:
        rerun_values = set(values)
        all_results = [
            r for r in all_results
            if not (r.get("param_name") == param_name and r.get("param_value") in rerun_values)
        ]
    already_done = {(r["param_name"], r["param_value"]) for r in all_results}

    for value in values:
        key = (param_name, value)

        if skip_existing and key in already_done:
            print(f"\n  Skipping {param_name}={value} (already in results)")
            continue

        print(f"\n{'─'*40}")
        print(f"  {param_name} = {value}")

        cfg = copy.deepcopy(base_config)
        set_nested(cfg, yaml_keys, value)

        if compress_only:
            # Keep model_path from base config so BOA loads the existing
            # trained model rather than retraining from scratch.
            pass
        else:
            # Remove model_path so BOA trains a fresh model for this config.
            cfg.pop("model_path", None)

        exp_name = f"sweep_{param_name}_{value}"
        cfg["name"] = exp_name
        write_config(cfg, exp_name)

        try:
            metrics = run_boa(exp_name, compress_only=compress_only, debug=debug)
        except subprocess.TimeoutExpired:
            print(f"  [ERROR] Timed out: {param_name}={value}")
            metrics = {}
        except Exception as e:
            print(f"  [ERROR] Failed: {param_name}={value}: {e}")
            metrics = {}

        result = {
            "param_name":  param_name,
            "param_value": value,
            "yaml_keys":   yaml_keys,
            "experiment":  exp_name,
            "metrics":     metrics,
        }
        all_results.append(result)
        already_done.add(key)
        # Save immediately so a mid-sweep dropout doesn't lose prior work
        save_results(all_results, results_file)

    print(f"\n{'='*60}")
    print(f"Sweep complete. {len(values)} values processed.")
    print(f"{'='*60}")

    return all_results

# there are now two other different modes.
'''
1. either compare different experiments across different parameters
here we check that the non-ignored parameters are the same and then compare the outputs
2. as before, compare a sweep across one parameter over one experiment
here we compare that the non-ignored parameters are the same apart from what is being changed. and then compare the outputs.
in theory, these two modes could be combined into a joint experiment a change + experiment b change. but that can wait until v3.
'''
def compare_experiments(
    runs_json_path: str,
    compare_params: list,
    results_file: Optional[str] = None,
    skip_existing: bool = True,
) -> list:

    """Compare distinct experiments along one or more output metrics.

    Verifies that all entries share the same config (excluding IGNORE_FIELDS
    and the compare_params themselves), then extracts metrics for plotting.

    Args:
        runs_json_path:  Path to runs.json.
        compare_params:  List of output fields to compare across experiments
                         e.g. ["ratio_excl_model", "decompress_mbps"]
        results_file:    Where to save results JSON. Defaults to RESULTS_FILE.
        skip_existing:   Skip experiments already present in results_file.

    Returns:
        Results list where param_name="experiment" and param_value=entry name.
    """
    results_file = results_file or RESULTS_FILE

    entries = [e for e in load_runs_json(runs_json_path) if e.get("training")]

    if len(entries) < 2:
        raise ValueError(f"Need at least 2 entries with training blocks to compare, got {len(entries)}")

    training_blocks = [e["training"] for e in entries]
    all_keys = set().union(*training_blocks) - IGNORE_FIELDS - set(compare_params)

    mismatches = {}  # compare keys but not the ignored ones (ones that we expect to be different)
    for key in sorted(all_keys):
        values = [t.get(key) for t in training_blocks]
        if len(set(str(v) for v in values)) > 1:
            mismatches[key] = values

    if mismatches:
        print("\n  [WARN] The following config fields differ between experiments:")
        for key, vals in mismatches.items():
            names = [e["name"] for e in entries]
            for name, val in zip(names, vals):
                print(f"    {name}: {key} = {val}")
        print("  Proceeding anyway — verify this is intentional.\n")
    else:
        print("  Config check passed — all non-ignored fields match across experiments.")

    all_results = load_results(results_file)
    if not skip_existing:
        all_results = [r for r in all_results if r.get("param_name") != "experiment"]
    already_done = {(r["param_name"], r["param_value"]) for r in all_results}

    for entry in entries:
        key = ("experiment", entry["name"])
        if skip_existing and key in already_done:
            print(f"  Skipping '{entry['name']}' (already in results)")
            continue

        metrics = extract_metrics_from_run(entry)
        print(f"  {entry['name']}: "
              + ", ".join(f"{p}={metrics.get(p)}" for p in compare_params))

        result = {
            "param_name":  "experiment",
            "param_value": entry["name"],
            "yaml_keys":   [],
            "experiment":  entry["name"],
            "metrics":     metrics,
            "compare_params": compare_params,
        }
        all_results.append(result)
        already_done.add(key)

    save_results(all_results, results_file)
    return all_results

# and here's the sweep mode from before -- just simplified because now we have Akshat's json
def run_sweep_from_json(
    runs_json_path: str,
    param_name: str,
    results_file: Optional[str] = None,
    skip_existing: bool = True,
) -> list:
    results_file = results_file or RESULTS_FILE
    entries = load_runs_json(runs_json_path)
    all_results = load_results(results_file)
    if not skip_existing:
        all_results = [r for r in all_results if r.get("param_name") != param_name]
    already_done = {(r["param_name"], r["param_value"]) for r in all_results}

    for entry in entries:
        training = entry.get("training") or {}
        # Check training block first; if absent, inspect GPU run entries (e.g. streams lives in runs[])
        value = training.get(param_name)
        if value is not None:
            candidates = [(value, None)]
        else:
            runs = entry.get("runs") or []
            gpu_runs = sorted(
                (r for r in runs if r.get("engine") in ("gpu", "int-gpu")),
                key=lambda r: r.get("ts", ""),
                reverse=True,
            )
            candidates = [
                (r.get(param_name), r)
                for r in gpu_runs
                if r.get(param_name) is not None
            ]

        if not candidates:
            print(f"  Skipping '{entry['name']}' — no field '{param_name}' found")
            continue

        for val, specific_run in candidates:
            key = (param_name, val)
            if key in already_done:
                print(f"  Skipping {param_name}={val} (already in results)")
                continue

            metrics = extract_metrics_from_run(entry, run=specific_run)
            print(f"  {entry['name']}: {param_name}={val} "
                  f"ratio={metrics.get('ratio_excl_model')} "
                  f"gpu_dec={metrics.get('decompress_mbps')} MB/s")

            result = {
                "param_name":  param_name,
                "param_value": val,
                "yaml_keys":   [],
                "experiment":  entry["name"],
                "metrics":     metrics,
            }
            all_results.append(result)
            already_done.add(key)

    save_results(all_results, results_file)
    return all_results


def _infer_dataset_label(args: argparse.Namespace) -> str:
    """Resolve a human-readable dataset label for the plot title."""
    if args.dataset_label:
        return args.dataset_label
    if args.dataset:
        return os.path.basename(args.dataset)
    if args.runs_json and os.path.exists(args.runs_json):
        for entry in load_runs_json(args.runs_json):
            training = entry.get("training") or {}
            if training.get("dataset_file"):
                return os.path.basename(training["dataset_file"])
            for run in entry.get("runs") or []:
                if run.get("dataset_file"):
                    return os.path.basename(run["dataset_file"])
    if DATASET_PATH:
        return os.path.basename(DATASET_PATH)
    return DATASET_LABEL


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    param_choices = sorted(set(PARAM_MAP.keys()) | SWEEP_FIELDS)
    p = argparse.ArgumentParser(
        description="Sweep a BOA YAML parameter and collect compression metrics.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Sweep chunks_count without retraining (compress/decompress only):
  python3 boa_sweep.py --param chunks_count --values 100 250 500 1000 --compress-only

  # Sweep model depth (retrains for each value):
  python3 boa_sweep.py --param num_layers --values 1 2 4 6

  # Compare experiments from a BOA runs.json file:
  python3 boa_sweep.py --compare-experiments --runs-json runs.sample.json

  # Sweep a parameter from a BOA runs.json file:
  python3 boa_sweep.py --runs-json runs.sample.json --param streams

  # Just plot existing results without running anything:
  python3 boa_sweep.py --param chunks_count --plot-only --results-file sweep_results.json
        """,
    )
    p.add_argument("--param", required=False, default=None, choices=param_choices,
                   help="Parameter to sweep")
    p.add_argument("--values", nargs="+", type=float, required=False, default=None,
                   help="Values to sweep over")
    p.add_argument("--base-experiment", default=None,
                   help="Base experiment template name (default: BOA_BASE_EXPERIMENT or 'test_bin_data')")
    p.add_argument("--dataset", default=None,
                   help="Path to flat binary dataset file (overrides base config file_path)")
    p.add_argument("--dataset-label", default=None,
                   help="Dataset name shown in plot title")
    p.add_argument("--results-file", default=None,
                   help="Path to sweep results JSON (default: BOA_RESULTS_FILE or 'sweep_results.json')")
    p.add_argument("--compress-only", action="store_true",
                   help="Skip training; use existing model for compress+decompress only. "
                        "Correct for sweeping chunks_count.")
    p.add_argument("--plot-only", action="store_true",
                   help="Skip running BOA; just plot results from --results-file")
    p.add_argument("--plot-data-path", default=None,
                   help="Path to export plot data JSON. Defaults to plot_data_<param>.json")
    p.add_argument("--no-resume", action="store_true",
                   help="Re-run all values even if already in results JSON")
    p.add_argument("--output-plot", default=None,
                   help="Path to save the plot PNG. Defaults to sweep_<param>.png")
    p.add_argument("--debug", action="store_true",
                   help="Print raw BOA output lines for debugging")
    p.add_argument("--runs-json", default=None,
                   help="Path to a runs.json file from BOA. If provided, reads metrics "
                        "directly instead of running BOA via subprocess.")
    p.add_argument("--compare-experiments", action="store_true",
                   help="Mode: compare distinct experiments against each other. "
                        "Verifies configs match and plots metrics side by side. "
                        "Requires --runs-json unless --plot-only is set.")
    p.add_argument("--compare-params", nargs="+", default=["ratio_excl_model", "decompress_mbps"],
                   help="Output metrics to compare across experiments when using "
                        "--compare-experiments. "
                        "Defaults to ratio_excl_model and decompress_mbps. "
                        "Example: --compare-params ratio_excl_model decompress_mbps test_bpp")
    return p.parse_args(argv)


def main(argv: Optional[list] = None) -> None:
    args = parse_args(argv)
    param = "experiment" if args.compare_experiments else args.param
    if not param:
        print("--param is required unless using --compare-experiments")
        raise SystemExit(1)

    results_file = args.results_file or RESULTS_FILE
    skip_existing = not args.no_resume

    # Cast to int for discrete params, keep float for lr
    int_params = {
        "num_layers", "d_model", "epochs", "seq_len",
        "batch_size", "chunks_count", "streams", "stream_length",
    }
    values = [int(v) for v in args.values] if (args.values and param in int_params) else (args.values or [])

    if not args.plot_only:
        if args.compare_experiments:
            if not args.runs_json:
                print("--compare-experiments requires --runs-json")
                raise SystemExit(1)
            all_results = compare_experiments(
                runs_json_path=args.runs_json,
                compare_params=args.compare_params,
                results_file=results_file,
                skip_existing=skip_existing,
            )
        elif args.runs_json:
            all_results = run_sweep_from_json(
                runs_json_path=args.runs_json,
                param_name=param,
                results_file=results_file,
                skip_existing=skip_existing,
            )
        else:
            if not values:
                print("--values is required when running a live sweep (without --runs-json or --plot-only)")
                raise SystemExit(1)
            all_results = run_sweep(
                param_name=param,
                values=values,
                skip_existing=skip_existing,
                compress_only=args.compress_only,
                base_experiment=args.base_experiment,
                dataset_path=args.dataset,
                results_file=results_file,
                debug=args.debug,
            )
    else:
        all_results = load_results(results_file)
        if not all_results:
            print(f"No results found at {results_file}. Run without --plot-only first.")
            raise SystemExit(1)

    output_path = args.output_plot or f"sweep_{param}.png"
    plot_data_path = args.plot_data_path or f"plot_data_{param}.json"
    dataset_label = _infer_dataset_label(args)
    plot_sweep(
        all_results,
        param_name=param,
        output_path=output_path,
        dataset_label=dataset_label,
        plot_data_path=plot_data_path,
    )


if __name__ == "__main__":
    main()
