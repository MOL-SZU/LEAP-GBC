"""LEAP-GBC-simple: two support bands, geometry-guided batches and one anchor per query.

Place this file next to the github-release checkout (or beside run_leap_gbc.py).
Use 'run' for native PlatEMO search or 'complete' for a saved EA prefix.
Notation follows the paper. Each row of archive_p is a direction p^(i).
The pool pairs each reference direction p with a fixed normalized target f_hat.
x_new and f_new are the rescaled decisions and their actual objective values.
Keys in saved results retain the original interchange format.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

# The research tree also contains a legacy package named leap.
HERE = Path(__file__).resolve().parent
SOURCE = HERE if (HERE / "run_leap_gbc.py").is_file() else HERE / "github-release"
if not (SOURCE / "run_leap_gbc.py").is_file():
    raise ImportError("LEAP_GBC_simple.py requires the LEAP-GBC release checkout.")
sys.path.insert(0, str(SOURCE))

import run_leap_gbc as native
from leap.archive import EPS, objectives_to_preferences
from leap.batched_completion import IncrementalArchive, ObjectiveCoverageIndex, diverse_batch
from leap.config import SUPPORTED_PROBLEMS, ExperimentConfig
from leap.holes import PreferenceNeighborhood, _support_scores, generate_simplex_candidates
from leap.io import ROOT, file_hash, read, write
from leap.modeling import evaluate_model, synchronize, train_model
from leap.platemo import validate_problem_consistency

if ROOT.resolve() != SOURCE.resolve():
    raise ImportError("A different leap package is loaded. Start a fresh Python process.")

METHOD = "LEAP-GBC-simple"
EXPLORATION = 0.05


@dataclass
class Directions:
    """Aligned rows of p and f_hat(p) with ordinary and boundary eligibility masks."""

    p: np.ndarray
    f_hat: np.ndarray
    main: np.ndarray
    boundary: np.ndarray


def build_directions(preferences, radii, budget, cfg, rng, threads):
    """Estimate f_hat(p) from initial archive directions and their L1 radii."""
    archive_p, archive_radii = preferences, radii
    neighborhood = PreferenceNeighborhood(archive_p, threads, support_leafsize=64)
    n_obj = archive_p.shape[1]
    p = generate_simplex_candidates(n_obj, max(budget, cfg.candidate_pool_size), rng)
    blocks = []
    total = supported = 0
    while True:
        _, support, _, f_hat = _support_scores(
            archive_p, p, cfg.hole_support_neighbors, neighborhood=neighborhood,
            block_size=8192, goal_radii=archive_radii, goal_neighbors=cfg.local_front_neighbors,
        )
        blocks.append((p, support, f_hat))
        total += len(p)
        supported += int((support >= cfg.hole_minimum_support).sum())
        if supported >= budget:
            break
        if not supported:
            raise ValueError("The initial pool has no directions with sufficient support.")
        # Grow only as needed. Do not sample a provisional batch before selection.
        extra = max(1024, int(np.ceil(1.10 * (budget - supported) / (supported / total))))
        p = rng.dirichlet(np.ones(n_obj), size=extra)

    p, support, f_hat = (np.concatenate(group) for group in zip(*blocks))
    main = support >= cfg.hole_minimum_support
    boundary = (support >= cfg.hole_boundary_probe_support_floor) & ~main
    return Directions(p, f_hat, main, boundary)


def select_batch(pool, gaps, used, main_size, boundary_size, cfg, rng):
    """Rank by archive gaps d_t(p), then spread the batch using temporary D(p)."""
    available = pool.main & ~used
    random_count = min(main_size, max(1, round(EXPLORATION * main_size)))
    random_ids = (
        rng.choice(np.flatnonzero(available), random_count, replace=False)
        if random_count else np.empty(0, int)
    )
    available[random_ids] = False
    # Geometry alone controls the ranking. Virtual insertions spread this batch only.
    unit_weights = np.broadcast_to(1.0, gaps.shape)

    def spread(mask, count):
        return diverse_batch(
            pool.f_hat, gaps, unit_weights, mask, count, cfg.completion_shortlist_factor,
        )

    ordinary = np.concatenate((spread(available, main_size - random_count), random_ids))
    boundary = spread(pool.boundary & ~used, boundary_size)
    return ordinary, boundary, random_ids


def generate_batch(groups, directions, archive, ideal, scale, bounds, model, problem, cfg, threads):
    """Generate and evaluate (x_new, f_new) from the same current archive for both groups."""
    nonnegative_f = np.maximum((archive.f - ideal) / scale, 0.0)
    direction_sums = nonnegative_f.sum(axis=1, keepdims=True)
    archive_p = np.divide(
        nonnegative_f, direction_sums,
        out=np.full_like(nonnegative_f, 1.0 / problem.n_obj), where=direction_sums > EPS,
    )
    lower, upper = bounds
    neighbors = {
        "tree": cKDTree(archive_p, copy_data=True),
        "normalized_decisions": np.clip((archive.x - lower) / (upper - lower), 0.0, 1.0),
    }
    # Separate inference calls preserve the numerical ordering of the verified runs.
    # Both read the same pre-batch archive. No update occurs between calls.
    decision_batches, objective_batches = [], []
    for ids in groups:
        if not len(ids):
            continue
        x_new, f_new, _ = evaluate_model(
            model, directions[ids], lower, upper, problem, cfg.device, cfg.model_inference_batch_size,
            archive_decisions=archive.x, archive_preferences=archive_p,
            refinement_enabled=True, refinement_neighborhood=neighbors, query_workers=threads,
            refinement_candidate_neighbors=cfg.local_refinement_candidate_neighbors,
            refinement_branch_neighbors=cfg.local_refinement_branch_neighbors,
            refinement_ridge=cfg.local_refinement_ridge,
        )
        decision_batches.append(x_new)
        objective_batches.append(f_new)
    return np.vstack(decision_batches), np.vstack(objective_batches)


def complete_front_simple(base_x, base_f, problem, config: ExperimentConfig, *,
                          ea_executed_fe=None, fitted_model=None, threads=1):
    """Complete an objective-unique nondominated EA archive. No reference front is read.

    A fitted model is optional for paired replays. By default the model is trained
    once on the initial archive. Indices refer to [base rows, completion rows].
    """
    cfg = config.validate()
    if cfg.ea_only or not cfg.local_refinement_enabled:
        raise ValueError("Simple completion requires the EA prefix and local refinement.")
    if threads < 1:
        raise ValueError("threads must be positive")
    base_x, base_f = np.asarray(base_x, float), np.asarray(base_f, float)
    if (not len(base_x) or base_x.shape != (len(base_f), problem.n_dim)
            or base_f.shape != (len(base_x), problem.n_obj)
            or not np.isfinite(base_x).all() or not np.isfinite(base_f).all()):
        raise ValueError("Invalid EA archive")
    total_budget, ea_budget, completion_budget = cfg.resolve_evaluation_budgets(problem.n_dim)
    ea_evaluations = ea_budget if ea_executed_fe is None else ea_executed_fe
    report_count = total_budget - ea_evaluations
    # The matched-FE reporting cutoff K includes the actual cost of the EA.
    if not 0 < report_count <= completion_budget:
        raise ValueError("EA execution leaves an invalid matched-FE prefix")
    lower, upper = (bound.detach().cpu().numpy().astype(float) for bound in (problem.lbound, problem.ubound))
    initial_p, ideal, nadir = objectives_to_preferences(base_f)
    scale = np.where(nadir - ideal > EPS, nadir - ideal, 1.0)
    initial_radii = np.maximum((base_f - ideal) / scale, 0.0).sum(axis=1)
    model, history = fitted_model, None
    if model is None:
        model, _, history = train_model(base_x, initial_p, lower, upper, problem.n_obj, cfg, cfg.seed)
    model.eval()
    synchronize(cfg.device)
    start = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    pool = build_directions(initial_p, initial_radii, completion_budget, cfg, rng, threads)
    requested = min(completion_budget - 1, int(round(completion_budget * cfg.hole_boundary_probe_fraction)))
    quota = min(requested, int(pool.boundary.sum()))
    archive = IncrementalArchive(base_x, base_f)
    active_ids = np.flatnonzero(pool.main | pool.boundary)
    coverage = ObjectiveCoverageIndex(pool.f_hat[active_ids], archive, ideal, scale, completion_budget, threads)
    gaps = np.full(len(pool.p), np.nan)
    gaps[active_ids] = coverage.distance
    used = np.zeros(len(pool.p), dtype=bool)
    random_mask = np.zeros_like(used)
    evaluated_batches, batches = [], []
    completed = probe_count = 0
    strict_idx = None
    while completed < completion_budget:
        size = min(cfg.completion_batch_size, completion_budget - completed)
        end = completed + size
        probes_due = end * quota // completion_budget - probe_count
        ordinary_ids, probe_ids, random_ids = select_batch(
            pool, gaps, used, size - probes_due, probes_due, cfg, rng,
        )
        ids = np.concatenate((ordinary_ids, probe_ids))
        if len(ids) != size or used[ids].any() or len(np.unique(ids)) != size:
            raise RuntimeError("Incomplete or repeated direction selection")
        used[ids] = True
        random_mask[random_ids] = True
        x_new, f_new = generate_batch(
            (ordinary_ids, probe_ids), pool.p, archive, ideal, scale, (lower, upper),
            model, problem, cfg, threads,
        )
        if len(x_new) != size or len(f_new) != size:
            raise RuntimeError("Unexpected number of evaluated candidates")
        # A native EA may finish its last generation beyond the nominal handoff.
        # Snapshot the exact prefix before any later row can dominate its members.
        if completed < report_count < end:
            snapshot = deepcopy(archive)
            snapshot.update(x_new[:report_count - completed], f_new[:report_count - completed])
            strict_idx = snapshot.ids.copy()
        survived = archive.update(x_new, f_new)
        if report_count == end:
            strict_idx = archive.ids.copy()
        gaps[active_ids] = coverage.update(archive)
        batches.append(dict(batch_index=len(batches), fill_fe=end, batch_fe=size,
                            boundary_fe=len(probe_ids), random_fe=len(random_ids), archive_size=len(archive.f),
                            retained_rate=float(survived.mean()), objective_goal_max_gap=float(gaps[pool.main].max())))
        evaluated_batches.append((ids, x_new, f_new))
        completed, probe_count = end, probe_count + len(probe_ids)

    synchronize(cfg.device)
    if probe_count != quota or strict_idx is None or int(used.sum()) != completion_budget:
        raise RuntimeError("Unexpected completion budget or missing matched archive")
    idx, all_x_new, all_f_new = (np.concatenate(group) for group in zip(*evaluated_batches))
    diagnostics = dict(
        candidate_count=len(pool.p), main_available=int(pool.main.sum()),
        boundary_available=int(pool.boundary.sum()), boundary_requested=requested,
        boundary_used=probe_count, random_used=int(random_mask.sum()), random_fraction=EXPLORATION,
        fill_executed_fe=completed, fill_used_fe=report_count, matched_fe=total_budget, actual_total_fe=ea_evaluations + completed,
        strict_archive_model_survivors=int((strict_idx >= len(base_x)).sum()),
        full_archive_model_survivors=int((archive.ids >= len(base_x)).sum()),
        completion_seconds=time.perf_counter() - start,
    )
    # Retain the NPZ interface. "targets" are fixed f_hat, while "model_f" is evaluated.
    return dict(
        model=model, training=history, diagnostics=diagnostics, batch_history=batches,
        model_x=all_x_new, model_f=all_f_new, gap_preferences=pool.p[idx], targets=pool.f_hat[idx],
        idx=idx, probe=pool.boundary[idx], random=random_mask[idx], final_idx=archive.ids,
        strict_idx=strict_idx, strict_sources=(strict_idx >= len(base_x)).astype(int),
        strict_x=np.vstack((base_x, all_x_new))[strict_idx], strict_f=np.vstack((base_f, all_f_new))[strict_idx],
    )


def complete(input_dir, output, *, device=None, threads=1):
    """Consume a native search receipt. Write only to the caller's new run directory."""
    source = Path(input_dir)
    receipt = read(source / "ea.json")
    if receipt["ea_only"] or file_hash(source / "ea_archive.npz") != receipt["archive_sha256"]:
        raise ValueError("Expected a verified completion input from an EA prefix")
    cfg = native.configuration(source / "experiment_config.json", device=device,
                               algorithms=(receipt["algorithm"],), problems=(receipt["problem"],),
                               n_objectives=receipt["objectives"])
    native.check_device(cfg.device, threads)
    problem = native.problem_for(receipt["problem"], receipt["objectives"], receipt["dimensions"])
    version = receipt.get("fe_ledger_version", 1)
    if version == 1:
        fill, keep = receipt["fill_executed_fe"], receipt["fill_used_fe"]
    elif version == 2 and receipt["fill_executed_fe"] == receipt["fill_used_fe"] == 0:
        fill, keep = receipt["fill_budget_fe"], receipt["strict_fill_budget_fe"]
    else:
        raise ValueError("Expected a version 1 or 2 search-stage receipt")
    budget = cfg.resolve_evaluation_budgets(problem.n_dim)
    if (receipt["seed"] != cfg.seed or budget != (receipt["total_fe"], receipt["ea_archive_fe"], fill)
            or receipt["ea_executed_fe"] + keep != budget[0] or not 0 < keep <= fill):
        raise ValueError("Search receipt and configuration disagree on seed or FE budget")
    with np.load(source / "ea_archive.npz", allow_pickle=False) as data:
        x0, f0 = data["base_x"], data["base_f"]
    validate_problem_consistency(x0, f0, problem, cfg.device, cfg.consistency_sample_size,
                                 cfg.consistency_relative_tolerance, cfg.consistency_absolute_tolerance)
    run = complete_front_simple(x0, f0, problem, cfg, ea_executed_fe=receipt["ea_executed_fe"], threads=threads)
    model, history = run.pop("model"), run.pop("training")
    diag, batches = run.pop("diagnostics"), run.pop("batch_history")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, output / "model.pt")
    native.save_arrays(output / "fronts.npz", base_x=x0, base_f=f0, **run)
    write(output / "training.json", history)
    write(output / "batch_history.json", batches)
    write(output / "diagnostics.json", diag)
    # The release input schema still contains fields for the old selector and diagnostics.
    settings = asdict(cfg)
    for key in ("gap_threshold_factor", "hole_boundary_probe_branches", "hole_extreme_gap_quantile",
                "direction_match_factor", "local_front_min_neighbors", "local_front_ridge",
                "local_front_error_quantile", "local_front_calibration_samples", "completion_method"):
        settings.pop(key, None)
    write(output / "experiment_config.json", settings)
    summary = {
        **receipt, **diag, "method": METHOD, "fe_ledger_version": 2,
        "fill_budget_fe": fill, "strict_fill_budget_fe": keep, "strict_points": len(run["strict_f"]),
        "training_seconds": history["training_time_seconds"], "threads": threads, "device": cfg.device,
        "algorithm_seconds": receipt["ea_seconds"] + history["training_time_seconds"] + diag["completion_seconds"],
        "front_sha256": file_hash(output / "fronts.npz"), "model_sha256": file_hash(output / "model.pt"),
        "script_sha256": file_hash(__file__), "source_manifest_sha256": file_hash(SOURCE / "RELEASE_MANIFEST.json"),
    }
    write(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    run = modes.add_parser("run", help="Run PlatEMO and complete the archive")
    run.add_argument("--problem", type=str.lower, choices=SUPPORTED_PROBLEMS, default="dtlz2")
    run.add_argument("--algorithm", choices=("NSGAII", "NSGAIII", "MOEAD"), default="NSGAII")
    run.add_argument("--n-objectives", type=int)
    run.add_argument("--population-size", type=int)
    run.add_argument("--max-fe", type=int)
    run.add_argument("--seed", type=int)
    run.add_argument("--config", type=Path)
    run.add_argument("--platemo-root")
    replay = modes.add_parser("complete", help="Train once on a previously saved EA prefix")
    replay.add_argument("--input", type=Path, required=True)
    for sub in (run, replay):
        sub.add_argument("--output", type=Path, required=True, help="New output directory")
        sub.add_argument("--device", choices=("cpu", "cuda"))
        sub.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.action == "run":
        defaults = read(args.config) if args.config else {}
        population = defaults.get("population_size", 100 if args.problem == "re21" else 91)
        cfg = native.configuration(
            args.config, algorithms=(args.algorithm,), problems=(args.problem,), runs=1, ea_only=False,
            n_objectives=args.n_objectives, seed=args.seed, max_fe=args.max_fe, platemo_root=args.platemo_root,
            device=args.device or defaults.get("device", "cpu"),
            population_size=population if args.population_size is None else args.population_size,
        )
        native.check_device(cfg.device, args.threads)
        if not cfg.platemo_root or not (Path(cfg.platemo_root) / "platemo.m").is_file():
            parser.error("Supply --platemo-root or PLATEMO_ROOT pointing to the directory with platemo.m")
        if args.n_objectives is not None and native.problem_for(args.problem, args.n_objectives).n_obj != args.n_objectives:
            parser.error("Objective count does not match the problem")
        if not cfg.local_refinement_enabled:
            parser.error("LEAP-GBC-simple requires local refinement")
        output = native.new_output(args.output)
        native.search(cfg, args.problem, args.algorithm, output)
        source = output
    else:
        source, output = args.input, native.new_output(args.output)
    print(json.dumps(complete(source, output, device=args.device, threads=args.threads), indent=2))


if __name__ == "__main__":
    main()
