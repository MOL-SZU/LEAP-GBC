"""Preference-space hole detection and auditable reason records."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .archive import EPS, as_2d


REASON_TEXT = {
    "below_gap_threshold": "geometric distance is below the hole threshold",
    "model_sample_budget_exhausted": "model evaluation budget is exhausted",
    "candidate_pool_exhausted": "the finite detection pool is exhausted",
    "model_nondominated": "the evaluated model candidate survives in the merged archive",
    "model_dominated": "the evaluated model candidate is dominated",
    "model_duplicate": "the evaluated model candidate duplicates an objective vector",
    "model_nonfinite": "the model candidate or objective vector is non-finite",
    "model_direction_mismatch": "the evaluated candidate missed its requested preference region",
    "model_unsupported_topology": "the local EA archive does not support one smooth front branch at this preference",
    "model_off_empirical_front": "the evaluated candidate lies behind the calibrated one-sided empirical-front envelope",
    "model_candidate_pending": "the candidate passed empirical diagnostics and awaits dominance filtering",
    "model_query_pending": "the selected query has not been classified",
}


def generate_simplex_candidates(
    n_objectives: int,
    pool_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a deterministic grid in 2-D or Dirichlet samples otherwise."""
    if n_objectives < 2 or pool_size < n_objectives:
        raise ValueError("The candidate pool must cover at least two objectives")
    if n_objectives == 2:
        first = np.linspace(0.0, 1.0, pool_size)
        return np.column_stack((first, 1.0 - first))
    fixed = np.vstack((np.eye(n_objectives), np.full((1, n_objectives), 1 / n_objectives)))
    random_count = max(0, pool_size - len(fixed))
    return np.vstack((fixed, rng.dirichlet(np.ones(n_objectives), size=random_count)))


class PreferenceNeighborhood:
    """A read-only tree and point spacings for one set of archive directions."""

    def __init__(self, preferences, workers=1, support_leafsize=None):
        self.values = np.asarray(preferences, dtype=float)
        self.tree = cKDTree(self.values, copy_data=True)
        self.workers = int(workers)
        self.support_tree = (
            cKDTree(self.values, copy_data=True, leafsize=support_leafsize)
            if support_leafsize is not None else None
        )
        if len(self.values) > 1:
            self.spacing = self.tree.query(self.values, k=2, workers=self.workers)[0][:, 1]
        else:
            self.spacing = np.full(len(self.values), np.inf)

    def query_support(self, points, count):
        if self.support_tree is None or count < 2 or count >= len(self.values):
            return self.tree.query(points, k=count, workers=self.workers)
        distances, indices = self.support_tree.query(points, k=count + 1, workers=self.workers)
        # A tie inside the prefix or at its cutoff can change the reference ID order.
        tied = np.any(distances[:, 1:] == distances[:, :-1], axis=1)
        distances, indices = distances[:, :count], indices[:, :count]
        if tied.any():
            distances[tied], indices[tied] = self.tree.query(points[tied], k=count, workers=self.workers)
        return distances, indices


def preference_spacing(preferences: np.ndarray, neighborhood=None) -> float:
    """Return the median positive nearest-neighbor distance."""
    values = as_2d(preferences)
    if len(values) < 2:
        return np.inf
    distances = (neighborhood.spacing if neighborhood is not None else
                 cKDTree(values).query(values, k=2)[0][:, 1])
    positive = distances[distances > EPS]
    return float(np.median(positive)) if len(positive) else np.inf


def _support_scores(
    observed: np.ndarray,
    candidates: np.ndarray,
    neighbors: int,
    neighborhood=None,
    block_size=None,
    goal_radii=None,
    goal_neighbors=None,
    nearest_ids_out=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure support around p and optionally estimate the fixed target f_hat(p)."""
    if neighborhood is not None:
        count = min(max(2, int(neighbors)), len(observed))
        nearest = np.empty(len(candidates), dtype=float)
        balance = np.empty(len(candidates), dtype=float)
        spacing = np.empty(len(candidates), dtype=float)
        f_hat = np.empty_like(candidates) if goal_radii is not None else None
        goal_count = min(max(1, int(goal_neighbors)), len(observed)) if f_hat is not None else 0
        if f_hat is not None and goal_count > count:
            raise ValueError("Goal neighbors cannot exceed support neighbors")
        chunk_size = len(candidates) if block_size is None else int(block_size)
        for start in range(0, len(candidates), max(1, chunk_size)):
            stop = min(start + chunk_size, len(candidates))
            candidate_p = candidates[start:stop]
            distances, indices = neighborhood.query_support(candidate_p, count)
            distances = np.asarray(distances).reshape(len(candidate_p), count)
            indices = np.asarray(indices).reshape(len(candidate_p), count)
            nearest[start:stop] = distances[:, 0]
            if nearest_ids_out is not None:
                nearest_ids_out[start:stop] = indices[:, 0]
            vectors = observed[indices] - candidate_p[:, None, :]
            lengths = np.linalg.norm(vectors, axis=2, keepdims=True)
            unit_offsets = np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > EPS)
            balance[start:stop] = 1.0 - np.clip(
                np.linalg.norm(unit_offsets.mean(axis=1), axis=1), 0.0, 1.0,
            )
            spacing[start:stop] = np.median(neighborhood.spacing[indices], axis=1)
            if f_hat is not None:
                # The old goal estimator queries k=goal_count independently.
                # Equal distances can change query order when k changes, so
                # those rows use the original exact query.
                neighbor_distances = distances[:, :goal_count].copy()
                neighbor_indices = indices[:, :goal_count].copy()
                if goal_count < count:
                    tied = np.any(np.diff(distances[:, :goal_count + 1], axis=1) == 0.0, axis=1)
                else:
                    tied = np.any(np.diff(distances[:, :goal_count], axis=1) == 0.0, axis=1)
                if np.any(tied):
                    neighbor_distances[tied], neighbor_indices[tied] = neighborhood.tree.query(
                        candidate_p[tied], k=goal_count, workers=neighborhood.workers,
                    )
                weights = 1.0 / np.maximum(neighbor_distances, EPS)
                weights /= weights.sum(axis=1, keepdims=True)
                estimated_radius = np.sum(weights * goal_radii[neighbor_indices], axis=1)
                f_hat[start:stop] = candidate_p * estimated_radius[:, None]
        if f_hat is not None:
            return nearest, balance, spacing, f_hat
        return nearest, balance, spacing
    tree = cKDTree(observed)
    count = min(max(2, int(neighbors)), len(observed))
    distances, indices = tree.query(candidates, k=count)
    distances = np.atleast_2d(distances)
    indices = np.atleast_2d(indices)
    if distances.shape[0] != len(candidates):
        distances = distances.T
        indices = indices.T

    nearest = distances[:, 0]
    if nearest_ids_out is not None:
        nearest_ids_out[:] = indices[:, 0]
    vectors = observed[indices] - candidates[:, None, :]
    lengths = np.linalg.norm(vectors, axis=2, keepdims=True)
    unit_offsets = np.divide(
        vectors,
        lengths,
        out=np.zeros_like(vectors),
        where=lengths > EPS,
    )
    balance = 1.0 - np.clip(np.linalg.norm(unit_offsets.mean(axis=1), axis=1), 0.0, 1.0)

    if len(observed) > 1:
        observed_spacing = tree.query(observed, k=2)[0][:, 1]
        local_spacing = np.median(observed_spacing[indices], axis=1)
    else:
        local_spacing = np.full(len(candidates), np.inf)
    return nearest, balance, local_spacing


def _weighted_choice(
    indices: np.ndarray,
    scores: np.ndarray,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if count <= 0 or not len(indices):
        return np.empty(0, dtype=int)
    count = min(int(count), len(indices))
    weights = np.maximum(np.asarray(scores, dtype=float), 0.0) + EPS
    return np.asarray(
        rng.choice(indices, size=count, replace=False, p=weights / weights.sum()),
        dtype=int,
    )


def select_gap_preferences(
    observed_preferences: np.ndarray,
    max_samples: int,
    candidate_pool_size: int,
    threshold_factor: float,
    rng: np.random.Generator,
    return_details: bool = False,
    exhaust_budget: bool = False,
    support_neighbors: int = 32,
    minimum_support: float = 0.20,
    extreme_gap_quantile: float = 0.95,
    neighborhood=None,
    support_block_size=None,
    query_workers: int = 1,
    skip_overwritten_pool_query: bool = False,
    goal_radii=None,
    goal_neighbors: int = 20,
    record_nearest_ids: bool = False,
) -> tuple:
    """Select gaps that are large enough and locally supported by the EA archive."""
    observed = as_2d(observed_preferences)
    spacing = preference_spacing(observed, neighborhood)
    if max_samples <= 0:
        diagnostics = {
            "normal_spacing": spacing,
            "gap_threshold": np.inf,
            "initial_max_gap": 0.0,
            "final_max_gap": 0.0,
        }
        selected = np.empty((0, observed.shape[1]))
        if not return_details:
            return selected, diagnostics
        empty = np.empty(0)
        return selected, diagnostics, {
            "candidate_preferences": selected,
            "initial_distances": empty,
            "final_distances": empty,
            "selected_indices": np.empty(0, dtype=int),
            "selected_above_threshold": np.empty(0, dtype=bool),
            "selection_order": np.empty(0, dtype=int),
            "stop_reason": "model_sample_budget_zero",
        }

    # Keep the configured detection pool larger than the FILL budget. Using
    # a pool of exactly max_samples and selecting every member would make the
    # hole-guided method identical to random preference sampling.
    pool_size = max(max_samples, candidate_pool_size)
    candidates = generate_simplex_candidates(observed.shape[1], pool_size, rng)
    id_type = np.int32 if len(observed) <= np.iinfo(np.int32).max else np.int64
    nearest_ids = np.empty(len(candidates), dtype=id_type) if record_nearest_ids else None
    scored = _support_scores(
        observed, candidates, support_neighbors, neighborhood, support_block_size,
        goal_radii=goal_radii, goal_neighbors=goal_neighbors, nearest_ids_out=nearest_ids,
    )
    initial_distances, support, local_spacing = scored[:3]
    cached_goals = scored[3] if goal_radii is not None else None
    distances = initial_distances.copy()
    threshold = threshold_factor * spacing if threshold_factor > 0 else 0.0
    threshold = float(threshold) if np.isfinite(threshold) else 0.0
    available = np.ones(len(candidates), dtype=bool)
    indices: list[int] = []
    above_threshold: list[bool] = []
    stop_reason = "candidate_pool_exhausted"

    if exhaust_budget:
        selection_count = min(max_samples, len(candidates))
        initial_candidate_count = len(candidates)
        expansion_rounds = 0
        supported = support >= minimum_support
        while np.count_nonzero(supported) < selection_count:
            supported_count = int(np.count_nonzero(supported))
            if supported_count == 0:
                raise ValueError(
                    "The detection pool contains no locally supported queries"
                )
            missing = selection_count - supported_count
            support_rate = supported_count / len(candidates)
            extra_count = max(
                1024,
                int(np.ceil(1.10 * missing / max(support_rate, EPS))),
            )
            extra_candidates = rng.dirichlet(
                np.ones(observed.shape[1]), size=extra_count
            )
            extra_ids = np.empty(len(extra_candidates), dtype=id_type) if record_nearest_ids else None
            extra_scored = _support_scores(
                observed, extra_candidates, support_neighbors, neighborhood, support_block_size,
                goal_radii=goal_radii, goal_neighbors=goal_neighbors, nearest_ids_out=extra_ids,
            )
            if record_nearest_ids:
                nearest_ids = np.concatenate((nearest_ids, extra_ids))
            extra_distances, extra_support, extra_spacing = extra_scored[:3]
            if cached_goals is not None:
                cached_goals = np.vstack((cached_goals, extra_scored[3]))
            candidates = np.vstack((candidates, extra_candidates))
            initial_distances = np.concatenate((initial_distances, extra_distances))
            distances = initial_distances.copy()
            support = np.concatenate((support, extra_support))
            local_spacing = np.concatenate((local_spacing, extra_spacing))
            supported = support >= minimum_support
            expansion_rounds += 1
        normalized_gap = np.divide(
            initial_distances,
            np.maximum(local_spacing, EPS),
            out=np.zeros_like(initial_distances),
            where=np.isfinite(local_spacing),
        )
        above_threshold = initial_distances > threshold + EPS
        hole_distances = initial_distances[above_threshold]
        extreme_limit = (
            float(np.quantile(hole_distances, extreme_gap_quantile))
            if len(hole_distances)
            else np.inf
        )
        unsupported_extreme = (
            (initial_distances > extreme_limit + EPS) & ~supported
        )
        gap_strength = 1.0 - np.exp(
            -np.maximum(normalized_gap - threshold_factor, 0.0)
        )
        selection_scores = gap_strength * (0.1 + 0.9 * support)
        selection_scores[~above_threshold | ~supported] = 0.0

        hole_indices = np.flatnonzero(selection_scores > 0.0)
        selected_indices = _weighted_choice(
            hole_indices,
            selection_scores[hole_indices],
            selection_count,
            rng,
        )
        remaining_count = selection_count - len(selected_indices)
        if remaining_count:
            remaining = np.setdiff1d(
                np.flatnonzero(supported), selected_indices, assume_unique=True
            )
            if len(remaining) < remaining_count:
                raise ValueError(
                    "The candidate pool contains too few locally supported queries; "
                    "increase candidate_pool_size instead of evaluating unsupported regions"
                )
            fallback_scores = support[remaining] * (initial_distances[remaining] + EPS)
            selected_indices = np.concatenate(
                (
                    selected_indices,
                    _weighted_choice(remaining, fallback_scores, remaining_count, rng),
                )
            )
        selected = candidates[selected_indices]
        selected_as_hole = initial_distances[selected_indices] > threshold + EPS
        covered_distances = (
            initial_distances if skip_overwritten_pool_query else
            cKDTree(np.vstack((observed, selected))).query(
                candidates, k=1, workers=query_workers,
            )[0]
        )
        diagnostics = {
            "normal_spacing": spacing,
            "gap_threshold": threshold,
            "initial_max_gap": float(initial_distances.max()),
            "final_max_gap": float(covered_distances.max()),
            "selected_count": len(selected),
            "hole_query_count": int(np.count_nonzero(selected_as_hole)),
            "coverage_refinement_query_count": int(
                len(selected) - np.count_nonzero(selected_as_hole)
            ),
            "candidate_count": len(candidates),
            "initial_candidate_count": initial_candidate_count,
            "candidate_pool_expansion_count": len(candidates) - initial_candidate_count,
            "candidate_pool_expansion_rounds": expansion_rounds,
            "selection_strategy": "support_aware_gap_sampling",
            "support_neighbors": int(min(support_neighbors, len(observed))),
            "minimum_support": float(minimum_support),
            "extreme_gap_quantile": float(extreme_gap_quantile),
            "extreme_gap_limit": extreme_limit if len(hole_distances) else None,
            "excluded_extreme_unsupported": int(np.count_nonzero(unsupported_extreme)),
            "excluded_low_support": int(np.count_nonzero(~supported)),
            "supported_candidate_count": int(np.count_nonzero(supported)),
            "median_candidate_support": float(np.median(support)),
        }
        if not return_details:
            return selected, diagnostics
        details = {
            "candidate_preferences": candidates,
            "initial_distances": initial_distances,
            "final_distances": covered_distances,
            "selected_indices": selected_indices,
            "selected_above_threshold": selected_as_hole,
            "selection_order": np.arange(len(selected), dtype=int),
            "support_scores": support,
            "local_spacing": local_spacing,
            "selection_scores": selection_scores,
            "eligible_candidate_mask": supported,
            "observed_preferences": observed,
            "support_neighbors": int(support_neighbors),
            "minimum_support": float(minimum_support),
            "threshold_factor": float(threshold_factor),
            "gap_threshold": threshold,
            "stop_reason": (
                "model_sample_budget_reached"
                if selection_count < len(candidates)
                else "candidate_pool_exhausted"
            ),
        }
        if cached_goals is not None:
            details["cached_objective_goals"] = cached_goals
        if record_nearest_ids:
            details["initial_nearest_ids"] = nearest_ids
        return selected, diagnostics, details

    for _ in range(min(max_samples, len(candidates))):
        masked = np.where(available, distances, -np.inf)
        index = int(np.argmax(masked))
        gap = float(masked[index])
        if not np.isfinite(gap) or gap <= EPS:
            break
        is_hole = gap > threshold + EPS
        if not is_hole and not exhaust_budget:
            stop_reason = "gap_threshold_reached"
            break
        indices.append(index)
        above_threshold.append(is_hole)
        available[index] = False
        distances = np.minimum(distances, np.linalg.norm(candidates - candidates[index], axis=1))
    else:
        stop_reason = (
            "candidate_pool_exhausted"
            if len(indices) == len(candidates)
            else "model_sample_budget_reached"
        )

    selected = candidates[indices] if indices else np.empty((0, observed.shape[1]))
    remaining = distances[available]
    diagnostics = {
        "normal_spacing": spacing,
        "gap_threshold": threshold,
        "initial_max_gap": float(initial_distances.max()),
        "final_max_gap": float(remaining.max()) if len(remaining) else 0.0,
        "selected_count": len(indices),
        "hole_query_count": int(np.count_nonzero(above_threshold)),
        "coverage_refinement_query_count": int(len(indices) - np.count_nonzero(above_threshold)),
        "candidate_count": len(candidates),
        "selection_strategy": "exact_greedy_maximin",
    }
    if not return_details:
        return selected, diagnostics
    return selected, diagnostics, {
        "candidate_preferences": candidates,
        **({"initial_nearest_ids": nearest_ids} if record_nearest_ids else {}),
        "initial_distances": initial_distances,
        "final_distances": distances,
        "selected_indices": np.asarray(indices, dtype=int),
        "selected_above_threshold": np.asarray(above_threshold, dtype=bool),
        "selection_order": np.arange(len(indices), dtype=int),
        "stop_reason": stop_reason,
    }


def boundary_probe_capacity(details: dict) -> int:
    """Return the number of unused low-support hole candidates."""
    support = np.asarray(details["support_scores"], dtype=float)
    distances = np.asarray(details["initial_distances"], dtype=float)
    minimum_support = float(details["minimum_support"])
    threshold = float(details["gap_threshold"])
    available = np.flatnonzero(
        (distances > threshold + EPS) & (support < minimum_support)
    )
    selected = np.asarray(details.get("selected_indices", []), dtype=int)
    if len(selected):
        available = np.setdiff1d(available, selected, assume_unique=False)
    return int(len(available))


def build_gap_records(
    details: dict,
    diagnostics: dict,
    model_statuses: np.ndarray,
    candidate_validation: dict | None = None,
    archive_statuses: np.ndarray | None = None,
) -> list[dict]:
    """Explain every detector candidate without benchmark-specific knowledge."""
    selected_order = details["selected_indices"].tolist()
    selected_lookup = {candidate: model for model, candidate in enumerate(selected_order)}
    selected_as_hole = details.get(
        "selected_above_threshold", np.ones(len(selected_order), dtype=bool)
    )
    threshold = float(diagnostics["gap_threshold"])
    records = []
    for candidate, preference in enumerate(details["candidate_preferences"]):
        model_index = selected_lookup.get(candidate, -1)
        if model_index >= 0:
            reason = (
                str(model_statuses[model_index])
                if model_index < len(model_statuses)
                else "model_query_pending"
            )
            phase = (
                str(details["query_phases"][model_index])
                if "query_phases" in details
                else ""
            )
            if phase == "boundary_probe":
                role = "low_support_boundary_probe"
            elif selected_as_hole[model_index]:
                role = "geometric_hole_query"
            else:
                role = "coverage_refinement_query"
        elif details["final_distances"][candidate] <= threshold + EPS:
            reason, role = "below_gap_threshold", "not_queried"
        elif details["stop_reason"] == "model_sample_budget_reached":
            reason, role = "model_sample_budget_exhausted", "not_queried"
        else:
            reason, role = "candidate_pool_exhausted", "not_queried"
        records.append(
            {
                "candidate_index": candidate,
                "model_index": model_index,
                "selected_for_model": model_index >= 0,
                "query_role": role,
                "initial_distance": float(details["initial_distances"][candidate]),
                "final_distance": float(details["final_distances"][candidate]),
                "reason_code": reason,
                "reason": REASON_TEXT[reason],
                "preference": preference.tolist(),
            }
        )
        if "support_scores" in details:
            records[-1]["support_score"] = float(details["support_scores"][candidate])
        if "selection_scores" in details:
            records[-1]["selection_score"] = float(details["selection_scores"][candidate])
        if model_index >= 0:
            phases = details.get("query_phases")
            records[-1]["allocation_phase"] = (
                str(phases[model_index])
                if phases is not None and model_index < len(phases)
                else (
                    "pilot"
                    if model_index < int(details.get("pilot_count", 0))
                    else "adaptive_followup"
                )
            )
        if model_index >= 0 and candidate_validation is not None:
            records[-1].update(
                {
                    "actual_preference": candidate_validation["actual_preferences"][model_index].tolist(),
                    "direction_error": float(candidate_validation["direction_error"][model_index]),
                    "direction_limit": float(candidate_validation["direction_limit"]),
                    "effective_direction_limit": float(
                        candidate_validation["effective_direction_limit"][model_index]
                    ),
                    "target_base_distance": float(
                        candidate_validation["target_base_distance"][model_index]
                    ),
                    "coverage_improvement": float(
                        candidate_validation["coverage_improvement"][model_index]
                    ),
                    "inside_empirical_hull": bool(
                        candidate_validation["inside_empirical_hull"][model_index]
                    ),
                    "candidate_radius": float(candidate_validation["candidate_radius"][model_index]),
                    "predicted_radius": float(candidate_validation["predicted_radius"][model_index]),
                    "relative_front_error": float(candidate_validation["relative_front_error"][model_index]),
                    "front_error_limit": float(candidate_validation["front_error_limit"]),
                    "local_fit_error": float(candidate_validation["local_fit_error"][model_index]),
                    "local_fit_error_limit": float(candidate_validation["local_fit_error_limit"]),
                    "branch_disagreement": float(candidate_validation["branch_disagreement"][model_index]),
                    "branch_disagreement_limit": float(candidate_validation["branch_disagreement_limit"]),
                    "local_support": bool(candidate_validation["local_support"][model_index]),
                }
            )
        if model_index >= 0 and archive_statuses is not None:
            archive_status = str(archive_statuses[model_index])
            records[-1].update(
                {
                    "archive_status": archive_status,
                    "archive_retained": archive_status == "model_nondominated",
                }
            )
    return records
