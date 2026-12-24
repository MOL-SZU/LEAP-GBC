"""Reference-free, real-evaluation feedback for LEAP-GBC completion.

The neural model, its training protocol and true-evaluation budget are unchanged.
Only evaluated, nondominated objective vectors update persistent coverage. Virtual
target insertions are used solely to spread a pending batch and are then discarded.
"""
from __future__ import annotations

import time
import copy

import numpy as np
from scipy.spatial import cKDTree

from .archive import EPS, nondominated_indices, objectives_to_preferences
from .holes import PreferenceNeighborhood, boundary_probe_capacity, select_gap_preferences
from .execution import CompletionExecution
from .modeling import evaluate_model, synchronize, train_model


class IncrementalArchive:
    """Exact batch update; compare new points only against the current first front."""

    def __init__(self, decisions: np.ndarray, objectives: np.ndarray):
        self.x = np.asarray(decisions, dtype=float).copy()
        self.f = np.asarray(objectives, dtype=float).copy()
        self.keys = {tuple(row) for row in self.f}
        self.ids = np.arange(len(self.f), dtype=np.int64)
        self.next_id = len(self.f)
        self.removed_ids = np.empty(0, dtype=np.int64)
        self.added_ids = np.empty(0, dtype=np.int64)
        self.added_f = np.empty((0, self.f.shape[1]))

    def update(self, decisions: np.ndarray, objectives: np.ndarray) -> np.ndarray:
        x, f = np.asarray(decisions, dtype=float), np.asarray(objectives, dtype=float)
        new_ids = np.arange(self.next_id, self.next_id + len(f), dtype=np.int64)
        self.next_id += len(f)
        self.removed_ids = np.empty(0, dtype=np.int64)
        self.added_ids = np.empty(0, dtype=np.int64)
        self.added_f = np.empty((0, self.f.shape[1]))
        retained = np.zeros(len(f), dtype=bool)
        indices = []
        seen = self.keys.copy()
        for i in range(len(f)):
            if not np.isfinite(x[i]).all() or not np.isfinite(f[i]).all():
                continue
            key = tuple(f[i])
            if key not in seen:
                indices.append(i)
                seen.add(key)
        if not indices:
            return retained
        indices = np.asarray(indices, dtype=int)
        indices = indices[nondominated_indices(f[indices])]
        new = f[indices]
        new_dominated = np.zeros(len(new), dtype=bool)
        old_dominated = np.zeros(len(self.f), dtype=bool)
        # All rows are distinct, so componentwise <= implies strict dominance.
        # Blocks bound temporary memory independently of the evaluation history.
        for start in range(0, len(new), 32):
            values = new[start:start + 32]
            new_le_old = values[:, None, 0] <= self.f[None, :, 0]
            old_le_new = values[:, None, 0] >= self.f[None, :, 0]
            for j in range(1, f.shape[1]):
                new_le_old &= values[:, None, j] <= self.f[None, :, j]
                old_le_new &= values[:, None, j] >= self.f[None, :, j]
            new_dominated[start:start + len(values)] = old_le_new.any(axis=1)
            old_dominated |= new_le_old.any(axis=0)
        accepted = indices[~new_dominated]
        retained[accepted] = True
        self.removed_ids = self.ids[old_dominated]
        self.added_ids = new_ids[accepted]
        self.added_f = f[accepted]
        for row in self.f[old_dominated]:
            self.keys.remove(tuple(row))
        self.keys.update(tuple(f[i]) for i in accepted)
        self.x = np.vstack((self.x[~old_dominated], x[accepted]))
        self.f = np.vstack((self.f[~old_dominated], f[accepted]))
        self.ids = np.concatenate((self.ids[~old_dominated], self.added_ids))
        return retained


class ObjectiveCoverageIndex:
    """Exact nearest-distance cache with insertions and lazy deletion repair.

    A cached nearest point that survives an update remains the nearest OLD
    point. Only new points can improve that distance. Full-front queries are
    needed only for goals whose nearest point was deleted and not replaced
    by an even closer insertion. This preserves full-query distances exactly.
    """

    def __init__(self, goals, archive, ideal, scale, evaluation_budget, query_workers=1):
        self.goals = goals
        self.query_workers = query_workers
        self.ideal, self.scale = ideal, scale
        self.alive = np.zeros(len(archive.f) + evaluation_budget, dtype=bool)
        self.alive[archive.ids] = True
        self.distance, index = cKDTree((archive.f - ideal) / scale).query(goals, workers=query_workers)
        self.nearest_id = archive.ids[index]

    def update(self, archive):
        self.alive[archive.removed_ids] = False
        self.alive[archive.added_ids] = True
        if len(archive.added_f):
            distance, index = cKDTree((archive.added_f - self.ideal) / self.scale).query(self.goals, workers=self.query_workers)
            improved = distance < self.distance
            self.distance[improved] = distance[improved]
            self.nearest_id[improved] = archive.added_ids[index[improved]]
        invalid = ~self.alive[self.nearest_id]
        if np.any(invalid):
            distance, index = cKDTree((archive.f - self.ideal) / self.scale).query(
                self.goals[invalid], workers=self.query_workers if np.count_nonzero(invalid)>=2048 else 1,
            )
            self.distance[invalid] = distance
            self.nearest_id[invalid] = archive.ids[index]
        return self.distance


def diverse_batch(
    goals: np.ndarray,
    residual: np.ndarray,
    reliability: np.ndarray,
    available: np.ndarray,
    count: int,
    shortlist_factor: int = 8,
) -> np.ndarray:
    """Spread fixed objective targets within one batch.

    The initial residual is d_t(p). The temporary priority D(p) accounts for
    distances to already selected targets, without changing archive coverage.
    """
    eligible = np.flatnonzero(available)
    count = min(int(count), len(eligible))
    if count <= 0:
        return np.empty(0, dtype=int)
    ranking_score = np.square(residual[eligible]) * reliability[eligible]
    limit = min(len(eligible), max(count, count * int(shortlist_factor)))
    if len(eligible) > limit:
        # Stable index tie-breaking makes replay reproducible.
        order = np.lexsort((eligible, -ranking_score))[:limit]
        eligible = eligible[order]
    priority = residual[eligible].copy()
    weight = reliability[eligible]
    active = np.ones(len(eligible), dtype=bool)
    selected = np.empty(count, dtype=int)
    for i in range(count):
        position = int(np.argmax(np.where(active, np.square(priority) * weight, -np.inf)))
        selected[i] = eligible[position]
        target_distance = np.linalg.norm(goals[eligible] - goals[selected[i]], axis=1)
        priority = np.minimum(priority, target_distance)
        # Prevent ties at zero residual from selecting a row twice.
        active[position] = False
    return selected


def fixed_objective_goals(
    candidates: np.ndarray,
    observed: np.ndarray,
    normalized_base: np.ndarray,
    neighbors: int,
    neighborhood=None,
    query_workers=1,
    block_size=None,
) -> np.ndarray:
    """Freeze a cheap local radial estimate using only the initial EA archive."""
    count = min(max(1, int(neighbors)), len(observed))
    tree = neighborhood.tree if neighborhood is not None else cKDTree(observed)
    radii = np.maximum(normalized_base, 0.0).sum(axis=1)
    result = np.empty_like(candidates)
    size = len(candidates) if block_size is None else int(block_size)
    for start in range(0, len(candidates), max(1, size)):
        stop = min(start + size, len(candidates))
        distance, index = tree.query(candidates[start:stop], k=count, workers=query_workers)
        distance = np.asarray(distance).reshape(stop-start, count)
        index = np.asarray(index).reshape(stop-start, count)
        weights = 1.0 / np.maximum(distance, EPS)
        weights /= weights.sum(axis=1, keepdims=True)
        prediction = np.sum(weights * radii[index], axis=1)
        result[start:stop] = candidates[start:stop] * prediction[:, None]
    return result


def coverage_gain(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Signed relative gain; nondominated deletion can make a gap larger."""
    return np.clip((before - after) / np.maximum(before, EPS), -1.0, 1.0)


def _candidate_region_indices(candidates: np.ndarray, packed: bool) -> np.ndarray:
    """Assign the sorted occupied-cell ranks used in the feedback records."""
    dimensions = candidates.shape[1] - 1
    if packed and 13**dimensions - 1 <= np.iinfo(np.int64).max:
        keys = np.zeros(len(candidates), dtype=np.int64)
        for j in range(dimensions):
            column = np.floor(candidates[:, j] * 12).astype(np.int64)
            if np.any((column < 0) | (column > 12)):
                break
            keys *= 13
            keys += column
        else:
            # Base 13 gives the same ordering as lexicographic sorting of the cells.
            return np.unique(keys, return_inverse=True)[1]
    cells = np.floor(candidates[:, :-1] * 12).astype(np.int64)
    return np.unique(cells, axis=0, return_inverse=True)[1]


def complete_front_batched(
    base_x, base_f, lower_bounds, upper_bounds, problem,
    total_fe_budget, ea_fe_budget, ea_fe_used, model_fe_budget,
    config, rng, seed, *, mechanism_mode="geometry_only", execution=None, strict_fill_fe=None,
    fitted_model=None, training_history=None, ea_executed_fe=None, include_gap_records=True,
) -> dict:
    from .runner import _empty_training_history, _finalize_completion

    config.validate()
    execution = (execution or CompletionExecution()).validate()
    workers = execution.query_workers if execution.reuse_neighbors else 1
    block_size = execution.support_block_size if execution.reuse_neighbors else None
    if strict_fill_fe is not None and not 0 <= strict_fill_fe <= model_fe_budget:
        raise ValueError("Strict FE cutoff must lie within the completion budget")
    if ea_executed_fe is not None:
        if ea_executed_fe < ea_fe_used or (strict_fill_fe is not None
                and ea_executed_fe + strict_fill_fe != total_fe_budget):
            raise ValueError("Executed EA evaluations and strict completion prefix disagree")
    started = time.perf_counter()
    hole_started = time.perf_counter()
    observed, ideal, nadir = objectives_to_preferences(base_f)
    scale = np.where(nadir - ideal > EPS, nadir - ideal, 1.0)
    normalized_base = (base_f - ideal) / scale
    neighborhood = (
        PreferenceNeighborhood(observed, workers, execution.support_leafsize)
        if execution.reuse_neighbors else None
    )
    _, gap_info, details = select_gap_preferences(
        observed, model_fe_budget, config.candidate_pool_size,
        config.gap_threshold_factor, rng, return_details=True,
        exhaust_budget=config.exhaust_model_fe_budget,
        support_neighbors=config.hole_support_neighbors,
        minimum_support=config.hole_minimum_support,
        extreme_gap_quantile=config.hole_extreme_gap_quantile,
        neighborhood=neighborhood, support_block_size=block_size, query_workers=workers,
        skip_overwritten_pool_query=execution.skip_overwritten_pool_query,
        goal_radii=(np.maximum(normalized_base, 0.0).sum(axis=1)
                    if execution.reuse_support_neighbors_for_goals else None),
        goal_neighbors=config.local_front_neighbors,
        record_nearest_ids=execution.reuse_final_preference_neighbors,
    )
    candidates = details["candidate_preferences"]
    goals = (details.pop("cached_objective_goals")
             if execution.reuse_support_neighbors_for_goals else
             fixed_objective_goals(
                 candidates, observed, normalized_base, config.local_front_neighbors,
                 neighborhood, workers, block_size,
             ))
    del neighborhood
    main_mask = np.asarray(details.get("eligible_candidate_mask", np.ones(len(candidates))), dtype=bool)
    support = np.asarray(details.get("support_scores", np.ones(len(candidates))))
    boundary_mask = (
        (support >= config.hole_boundary_probe_support_floor)
        & (support < config.hole_minimum_support)
        & (details["initial_distances"] > gap_info["gap_threshold"] + EPS)
    )
    requested_boundary = min(max(0, model_fe_budget - 1), int(round(model_fe_budget * config.hole_boundary_probe_fraction)))
    boundary_count = min(requested_boundary, int(boundary_mask.sum()), boundary_probe_capacity(details))
    if int(main_mask.sum()) < model_fe_budget - boundary_count:
        raise RuntimeError("Too few supported targets for the frozen completion budget")
    simplify_geometry = mechanism_mode == "geometry_only" and execution.simplify_geometry_bookkeeping
    regions = _candidate_region_indices(candidates, packed=simplify_geometry)
    if simplify_geometry:
        reliability = np.broadcast_to(np.float64(1.0), (len(candidates),))
    else:
        region_count = int(regions.max()) + 1 if len(regions) else 0
        alpha, beta = np.ones(region_count), np.ones(region_count)
        stale = np.zeros(region_count, dtype=int)
        cooldown_until = np.zeros(region_count, dtype=int)
    used = np.zeros(len(candidates), dtype=bool)
    archive = IncrementalArchive(base_x, base_f)
    strict_archive = copy.deepcopy(archive) if strict_fill_fe == 0 else None
    covered_rows = None
    if execution.compact_objective_coverage:
        eligible = main_mask | boundary_mask
        if not np.all(eligible):
            covered_rows = np.flatnonzero(eligible)
        del eligible
    coverage_index = ObjectiveCoverageIndex(
        goals if covered_rows is None else goals[covered_rows],
        archive, ideal, scale, model_fe_budget, workers,
    )
    if covered_rows is None:
        residual = coverage_index.distance
    else:
        # Preserve the existing global row numbers in selection and the RNG.
        # Inactive ranks are never read by selection or coverage reports.
        residual = np.full(len(goals), np.nan, dtype=np.float64)
        residual[covered_rows] = coverage_index.distance
    initial_residual = residual.copy()
    hole_seconds = time.perf_counter() - hole_started
    training = _empty_training_history(seed)
    if model_fe_budget:
        if fitted_model is None:
            model, _, training = train_model(base_x, observed, lower_bounds, upper_bounds, problem.n_obj, config, seed)
        else:
            if training_history is None:
                raise ValueError("A pretrained model requires its training history")
            model, training = fitted_model, training_history.copy()
        synchronize(config.device)
    generation_seconds = 0.0
    feedback_seconds = 0.0
    local_refinement_seconds = 0.0
    selected_all, phases, hole_labels = [], [], []
    decisions, objectives, batch_history, candidate_feedback = [], [], [], []
    spent = boundary_spent = 0
    batch_index = 0
    while spent < model_fe_budget:
        batch_started = time.perf_counter()
        select_started = time.perf_counter()
        size = min(config.completion_batch_size, model_fe_budget - spent)
        boundary_due = (spent + size) * boundary_count // model_fe_budget - boundary_spent
        main_size = size - boundary_due
        if not simplify_geometry:
            reliability = alpha[regions] / (alpha[regions] + beta[regions])
            if mechanism_mode == "geometry_only":
                reliability.fill(1.0)
            elif mechanism_mode != "batched_no_cooldown":
                reliability[cooldown_until[regions] > batch_index] *= 0.1
        main_available = main_mask & ~used
        # Small deliberate probes keep unlucky/failed regions recoverable.
        exploration_size = min(main_size, max(1, int(round(main_size * 0.05)))) if main_size else 0
        explore_pool = np.flatnonzero(main_available)
        explore = rng.choice(explore_pool, size=exploration_size, replace=False) if exploration_size else np.empty(0, dtype=int)
        main_available[explore] = False
        chosen = diverse_batch(goals, residual, reliability, main_available, main_size - len(explore), config.completion_shortlist_factor)
        main = np.concatenate((chosen, explore))
        boundary = diverse_batch(goals, residual, reliability, boundary_mask & ~used, boundary_due, config.completion_shortlist_factor)
        selected = np.concatenate((main, boundary))
        if len(selected) != size or len(np.unique(selected)) != size:
            raise RuntimeError("Batch target allocation failed")
        used[selected] = True
        before = residual[selected].copy()
        selection_seconds = time.perf_counter() - select_started
        hole_seconds += selection_seconds
        current_positive = np.maximum((archive.f - ideal) / scale, 0.0)
        totals = current_positive.sum(axis=1, keepdims=True)
        current_preferences = np.divide(current_positive, totals, out=np.full_like(current_positive, 1.0 / problem.n_obj), where=totals > EPS)
        eval_started = time.perf_counter()
        refinement_neighborhood = None
        if execution.reuse_neighbors and config.local_refinement_enabled:
            lower = np.asarray(lower_bounds, dtype=float)
            ranges = np.asarray(upper_bounds, dtype=float) - lower
            refinement_neighborhood = {
                "tree": cKDTree(current_preferences, copy_data=True),
                "normalized_decisions": np.clip((archive.x - lower) / ranges, 0.0, 1.0),
            }
        x_parts, f_parts = [], []
        for indices, is_boundary in ((main, False), (boundary, True)):
            if not len(indices):
                continue
            kwargs = {}
            if is_boundary:
                kwargs = {"refinement_branch_ranks": np.arange(boundary_spent, boundary_spent + len(indices)), "refinement_maximum_branches": config.hole_boundary_probe_branches}
            x, f, refinement = evaluate_model(
                model, candidates[indices], lower_bounds, upper_bounds, problem,
                config.device, config.model_inference_batch_size,
                archive_decisions=archive.x, archive_preferences=current_preferences,
                refinement_enabled=config.local_refinement_enabled,
                refinement_candidate_neighbors=config.local_refinement_candidate_neighbors,
                refinement_branch_neighbors=config.local_refinement_branch_neighbors,
                refinement_ridge=config.local_refinement_ridge, **kwargs,
                refinement_neighborhood=refinement_neighborhood, query_workers=workers,
            )
            x_parts.append(x)
            f_parts.append(f)
            local_refinement_seconds += refinement.get("seconds", 0.0)
        synchronize(config.device)
        generation_elapsed = time.perf_counter() - eval_started
        generation_seconds += generation_elapsed
        x, f = np.vstack(x_parts), np.vstack(f_parts)
        del refinement_neighborhood
        feedback_started = time.perf_counter()
        current_normalized = (archive.f - ideal) / scale
        finite = np.isfinite(f).all(axis=1)
        novelty = np.full(len(f), np.nan)
        novelty[finite] = cKDTree(current_normalized).query((f[finite] - ideal) / scale)[0]
        if strict_fill_fe is not None and spent < strict_fill_fe <= spent + len(f):
            strict_archive = copy.deepcopy(archive)
            keep_count = strict_fill_fe - spent
            strict_archive.update(x[:keep_count], f[:keep_count])
        retained = archive.update(x, f)
        # Exact current-front distances; repair deleted nearest points lazily.
        updated_residual = coverage_index.update(archive)
        if covered_rows is None:
            residual = updated_residual
        else:
            residual[covered_rows] = updated_residual
        gain = coverage_gain(before, residual[selected])
        credited = np.where(retained, gain, np.minimum(gain, 0.0))
        if not simplify_geometry:
            positive = np.maximum(credited, 0.0)
            alpha = 1.0 + 0.95 * (alpha - 1.0)
            beta = 1.0 + 0.95 * (beta - 1.0)
            np.add.at(alpha, regions[selected], positive)
            np.add.at(beta, regions[selected], 1.0 - positive)
            for region in np.unique(regions[selected]):
                local = credited[regions[selected] == region]
                stale[region] = stale[region] + 1 if local.mean() < 0.02 else 0
                if stale[region] >= 3:
                    cooldown_until[region] = batch_index + 4
                    stale[region] = 0
        feedback_elapsed = time.perf_counter() - feedback_started
        feedback_seconds += feedback_elapsed
        batch_phase = ["batched_feedback"] * len(main) + ["boundary_probe"] * len(boundary)
        for i, candidate in enumerate(selected):
            candidate_feedback.append({
                "model_index": spent + i, "batch_index": batch_index,
                "candidate_index": int(candidate), "region": int(regions[candidate]),
                "target_gap_before": float(before[i]), "target_gap_after": float(residual[candidate]),
                "priority_before_batch": float(before[i] ** 2 * reliability[candidate]),
                "signed_coverage_gain": float(gain[i]), "credited_coverage_gain": float(credited[i]),
                "novelty_to_previous_archive": float(novelty[i]) if finite[i] else None,
                **({} if finite[i] else {"novelty_unavailable_reason": "nonfinite_objectives"}),
                "retained_at_batch_end": bool(retained[i]),
            })
        spent += size
        boundary_spent += len(boundary)
        selected_all.extend(selected.tolist())
        phases.extend(batch_phase)
        hole_labels.extend((details["initial_distances"][selected] > gap_info["gap_threshold"] + EPS).tolist())
        decisions.append(x)
        objectives.append(f)
        supported_residual = residual[main_mask]
        batch_history.append({
            "batch_index": batch_index, "fill_fe": spent, "batch_fe": size,
            "boundary_fe": len(boundary), "archive_size": len(archive.f),
            "objective_goal_max_gap": float(supported_residual.max()),
            "objective_goal_p95_gap": float(np.quantile(supported_residual, 0.95)),
            "mean_credited_gain": float(credited.mean()),
            "positive_gain_rate": float(np.mean(credited > 0.02)),
            "retained_rate": float(retained.mean()),
            "selection_seconds": selection_seconds,
            "generation_evaluation_seconds": generation_elapsed,
            "feedback_seconds": feedback_elapsed,
            "batch_seconds": time.perf_counter() - batch_started,
        })
        batch_index += 1
    selected_all = np.asarray(selected_all, dtype=int)
    gap_preferences = candidates[selected_all]
    model_x = np.vstack(decisions) if decisions else np.empty((0, len(lower_bounds)))
    model_f = np.vstack(objectives) if objectives else np.empty((0, problem.n_obj))
    details["selected_indices"] = selected_all
    details["selection_order"] = np.arange(len(selected_all), dtype=int)
    details["selected_above_threshold"] = np.asarray(hole_labels, dtype=bool)
    details["query_phases"] = phases
    details["pilot_count"] = 0
    details["followup_count"] = len(model_f) - boundary_spent
    if not execution.remove_duplicate_query:
        details["final_distances"] = cKDTree(
            np.divide(np.maximum((archive.f - ideal) / scale, 0.0), np.maximum(np.maximum((archive.f - ideal) / scale, 0.0).sum(axis=1, keepdims=True), EPS))
        ).query(candidates, workers=workers)[0]
    gap_info.update({
        "completion_strategy": "batched", "completion_batch_size": config.completion_batch_size,
        "selection_strategy": ("geometric_residual_with_batch_dispersion" if mechanism_mode == "geometry_only"
                               else "region_weighted_residual_with_batch_dispersion"),
        "pilot_query_count": 0, "pilot_success_count": 0, "pilot_success_rate": 0.0,
        "followup_query_count": len(model_f) - boundary_spent,
        "boundary_probe_query_count": boundary_spent,
        "boundary_probe_requested_count": requested_boundary,
        "boundary_probe_available_count": int(boundary_mask.sum()),
        "boundary_probe_shortfall": requested_boundary - boundary_spent,
        "hole_query_count": int(np.count_nonzero(hole_labels)),
        "coverage_refinement_query_count": len(hole_labels) - int(np.count_nonzero(hole_labels)),
        "generated_local_followup_count": 0, "adaptive_fallback": "none",
        "batch_history": batch_history, "candidate_feedback": candidate_feedback,
        "feedback_seconds": feedback_seconds,
        "coverage_goal_definition": "fixed_initial_archive_local_radial_objective_estimate",
        "initial_objective_goal_max_gap": float(initial_residual[main_mask].max()) if np.any(main_mask) else 0.0,
        "final_objective_goal_max_gap": float(residual[main_mask].max()) if np.any(main_mask) else 0.0,
        "reference_pf_used_by_controller": False,
        "feedback_gain_decay": None if mechanism_mode == "geometry_only" else 0.95,
        "feedback_exploration_fraction": 0.05, "feedback_region_bins": 12,
        "feedback_cooldown_batches": 0 if mechanism_mode in ("geometry_only", "batched_no_cooldown") else 3,
    })
    refinement = {
        "enabled": config.local_refinement_enabled,
        "strategy": "mlp_guided_local_affine_fit" if config.local_refinement_enabled else "disabled",
        "seconds": local_refinement_seconds,
        "reference_pf_used": False,
        "additional_true_evaluations": 0,
    }
    result = _finalize_completion(
        base_x=base_x, base_f=base_f, model_x=model_x, model_f=model_f,
        total_fe_budget=total_fe_budget, ea_fe_budget=ea_fe_budget, ea_archive_fe=ea_fe_used,
        ea_executed_fe=ea_executed_fe, include_gap_records=include_gap_records,
        model_fe_budget=model_fe_budget, config=config, observed=observed,
        empirical_ideal=ideal, empirical_nadir=nadir, gap_preferences=gap_preferences,
        gap_info=gap_info, gap_details=details, training=training,
        refinement=refinement, generation_seconds=generation_seconds,
        pilot_validation_seconds=0.0, hole_seconds=hole_seconds + feedback_seconds,
        started=started,
        surviving_original_indices=archive.ids if execution.reuse_archive else None,
        query_workers=workers,
    )
    result["completion_stage_times"]["coverage_feedback"] = feedback_seconds
    result.setdefault("_exact_experiment_stats", {})["active_objective_rows"] = (
        len(goals) if covered_rows is None else len(covered_rows)
    )
    if strict_archive is not None:
        result["strict_completed_x"] = strict_archive.x
        result["strict_completed_f"] = strict_archive.f
        result["strict_completed_sources"] = (strict_archive.ids >= len(base_f)).astype(int)
        gap_info["strict_archive_model_survivors"] = int(np.count_nonzero(result["strict_completed_sources"]))
        gap_info["fill_used_fe"] = strict_fill_fe
    return result
