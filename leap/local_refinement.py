"""MLP-guided local regression on the current nondominated archive."""

from __future__ import annotations

import time

import numpy as np
from scipy.spatial import cKDTree


EPS = 1e-12


def _weighted_local_affine(
    target_preferences: np.ndarray,
    archive_preferences: np.ndarray,
    normalized_archive_decisions: np.ndarray,
    neighbor_indices: np.ndarray,
    ridge: float,
) -> np.ndarray:
    """Fit x_hat at the requested p using pairs (archive_p, normalized_archive_x)."""
    local_p = archive_preferences[neighbor_indices]
    local_normalized_x = normalized_archive_decisions[neighbor_indices]
    direction_offsets = local_p[:, :, :-1] - target_preferences[:, None, :-1]
    direction_distances = np.linalg.norm(
        local_p - target_preferences[:, None, :], axis=2
    )
    weights = 1.0 / np.maximum(direction_distances, EPS)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), EPS)
    design = np.concatenate((np.ones((*direction_offsets.shape[:2], 1)), direction_offsets), axis=2)
    gram = np.einsum("nki,nkj,nk->nij", design, design, weights)
    rhs = np.einsum("nki,nkd,nk->nid", design, local_normalized_x, weights)
    regularizer = np.eye(design.shape[2]) * ridge
    regularizer[0, 0] = EPS
    coefficients = np.linalg.solve(gram + regularizer[None, :, :], rhs)
    # At p the direction offset is zero, so the fitted intercept gives x_hat.
    return np.clip(coefficients[:, 0, :], 0.0, 1.0)


def refine_model_decisions(
    model_decisions: np.ndarray,
    target_preferences: np.ndarray,
    archive_decisions: np.ndarray,
    archive_preferences: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    candidate_neighbors: int = 64,
    branch_neighbors: int = 32,
    ridge: float = 1e-6,
    branch_ranks: np.ndarray | None = None,
    maximum_branches: int = 1,
    neighborhood=None,
    query_workers: int = 1,
) -> tuple[np.ndarray, dict]:
    """Use the MLP prediction to select local samples for each direction p.

    The current archive supplies both the directions and their paired decisions.
    Regression yields x_hat in the unit box. Rescaling yields x_new for evaluation.
    The public preference arguments retain their original names for callers.
    """
    started = time.perf_counter()
    mlp_decisions = np.asarray(model_decisions, dtype=float)
    selected_p = np.asarray(target_preferences, dtype=float)
    archive_x = np.asarray(archive_decisions, dtype=float)
    archive_p = np.asarray(archive_preferences, dtype=float)
    lower = np.asarray(lower_bounds, dtype=float)
    upper = np.asarray(upper_bounds, dtype=float)

    if mlp_decisions.ndim != 2 or archive_x.ndim != 2:
        raise ValueError("Model and archive decisions must be two-dimensional")
    if selected_p.ndim != 2 or archive_p.ndim != 2:
        raise ValueError("Selected and archive directions must be two-dimensional")
    if len(mlp_decisions) != len(selected_p):
        raise ValueError("Model decisions and selected directions must have equal rows")
    if len(archive_x) != len(archive_p):
        raise ValueError("Archive decisions and directions must have equal rows")
    if mlp_decisions.shape[1] != archive_x.shape[1]:
        raise ValueError("Model and archive decision dimensions do not match")
    if selected_p.shape[1] != archive_p.shape[1]:
        raise ValueError("Selected and archive direction dimensions do not match")
    if candidate_neighbors < 2:
        raise ValueError("candidate_neighbors must be at least 2")
    if branch_neighbors < selected_p.shape[1]:
        raise ValueError("branch_neighbors must be at least the objective count")
    if branch_neighbors > candidate_neighbors:
        raise ValueError("branch_neighbors cannot exceed candidate_neighbors")
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    if maximum_branches < 1:
        raise ValueError("maximum_branches must be positive")
    if branch_ranks is not None and len(branch_ranks) != len(mlp_decisions):
        raise ValueError("branch_ranks must match the number of model candidates")
    ranges = upper - lower
    if np.any(ranges <= 0):
        raise ValueError("Every decision variable must have a positive range")

    diagnostics = {
        "enabled": True,
        "strategy": "mlp_branch_selection_plus_weighted_local_affine_fit",
        "candidate_neighbors": 0,
        "branch_neighbors": 0,
        "ridge": float(ridge),
        "refined_candidates": 0,
        "fallback_candidates": int(len(mlp_decisions)),
        "median_normalized_correction": 0.0,
        "p90_normalized_correction": 0.0,
        "seconds": 0.0,
        "reference_pf_used": False,
        "additional_true_evaluations": 0,
        "maximum_branches": int(maximum_branches),
    }
    if not len(mlp_decisions) or len(archive_x) < selected_p.shape[1]:
        diagnostics["seconds"] = time.perf_counter() - started
        return mlp_decisions.copy(), diagnostics

    normalized_mlp_x = np.clip((mlp_decisions - lower) / ranges, 0.0, 1.0)
    normalized_archive_x = (neighborhood["normalized_decisions"] if neighborhood is not None
                          else np.clip((archive_x - lower) / ranges, 0.0, 1.0))
    candidate_count = min(int(candidate_neighbors), len(archive_x))
    branch_count = min(int(branch_neighbors), candidate_count)
    if branch_count < selected_p.shape[1]:
        diagnostics["seconds"] = time.perf_counter() - started
        return mlp_decisions.copy(), diagnostics

    tree = neighborhood["tree"] if neighborhood is not None else cKDTree(archive_p)
    _, candidate_indices = tree.query(selected_p, k=candidate_count, workers=query_workers if len(selected_p)>=2048 else 1)
    candidate_indices = np.asarray(candidate_indices, dtype=int)
    if candidate_indices.ndim == 1:
        candidate_indices = candidate_indices[:, None]

    normalized_neighbor_x = normalized_archive_x[candidate_indices]
    mlp_distance = np.sum(
        np.square(normalized_neighbor_x - normalized_mlp_x[:, None, :]), axis=2
    )
    anchor_position = np.argmin(mlp_distance, axis=1)
    if branch_ranks is not None and maximum_branches > 1:
        requested = np.asarray(branch_ranks, dtype=int) % int(maximum_branches)
        diverse_positions = np.empty((len(mlp_decisions), maximum_branches), dtype=int)
        diverse_positions[:, 0] = anchor_position
        min_distance = np.sum(
            np.square(
                normalized_neighbor_x
                - normalized_neighbor_x[np.arange(len(mlp_decisions)), anchor_position][:, None, :]
            ),
            axis=2,
        )
        for branch in range(1, maximum_branches):
            next_position = np.argmax(min_distance, axis=1)
            diverse_positions[:, branch] = next_position
            next_distance = np.sum(
                np.square(
                    normalized_neighbor_x
                    - normalized_neighbor_x[np.arange(len(mlp_decisions)), next_position][:, None, :]
                ),
                axis=2,
            )
            min_distance = np.minimum(min_distance, next_distance)
        anchor_position = diverse_positions[np.arange(len(mlp_decisions)), requested]
    anchors = normalized_neighbor_x[np.arange(len(mlp_decisions)), anchor_position]
    anchor_distance = np.sum(
        np.square(normalized_neighbor_x - anchors[:, None, :]), axis=2
    )
    branch_positions = np.argpartition(
        anchor_distance, kth=branch_count - 1, axis=1
    )[:, :branch_count]
    neighbor_indices = np.take_along_axis(
        candidate_indices, branch_positions, axis=1
    )

    x_hat = _weighted_local_affine(
        selected_p, archive_p, normalized_archive_x, neighbor_indices, ridge
    )
    finite = np.isfinite(x_hat).all(axis=1)
    x_hat[~finite] = normalized_mlp_x[~finite]
    x_new = x_hat * ranges + lower

    corrections = np.linalg.norm(x_hat - normalized_mlp_x, axis=1)
    diagnostics.update(
        {
            "candidate_neighbors": int(candidate_count),
            "branch_neighbors": int(branch_count),
            "refined_candidates": int(np.count_nonzero(finite)),
            "fallback_candidates": int(np.count_nonzero(~finite)),
            "median_normalized_correction": float(np.median(corrections)),
            "p90_normalized_correction": float(np.quantile(corrections, 0.9)),
            "branch_selection": (
                "diverse_farthest_anchor_rotation"
                if branch_ranks is not None and maximum_branches > 1
                else "nearest_to_model_output"
            ),
            "seconds": float(time.perf_counter() - started),
        }
    )
    return x_new, diagnostics
