"""Pareto-set model training and true objective evaluation."""

from __future__ import annotations

import copy
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .config import ExperimentConfig
from .local_refinement import refine_model_decisions

try:
    import schedulefree
except ImportError:
    schedulefree = None


class ParetoSetModel(nn.Module):
    """The MLP h_theta(p) maps a reference direction to a normalized decision."""

    def __init__(self, n_dim: int, n_obj: int, hidden_width: int):
        super().__init__()
        if hidden_width <= 0:
            raise ValueError("hidden_width must be positive")
        self.fc1 = nn.Linear(n_obj, hidden_width)
        self.fc2 = nn.Linear(hidden_width, hidden_width)
        self.fc3 = nn.Linear(hidden_width, n_dim)

    def forward(self, preference: torch.Tensor) -> torch.Tensor:
        values = torch.relu(self.fc1(preference))
        values = torch.relu(self.fc2(values))
        return torch.sigmoid(self.fc3(values)).to(torch.float64)


class PreferenceDataset(Dataset):
    def __init__(self, preferences: torch.Tensor, decisions: torch.Tensor):
        self.preferences = preferences
        self.decisions = decisions

    def __len__(self) -> int:
        return len(self.preferences)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.preferences[index], self.decisions[index]


def synchronize(device: torch.device | str) -> None:
    value = torch.device(device)
    if value.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(value)


def train_model(
    decisions: np.ndarray,
    preferences: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    n_objectives: int,
    config: ExperimentConfig,
    training_seed: Optional[int] = None,
) -> tuple[ParetoSetModel, object, dict]:
    """Fit h_theta on initial direction and normalized decision pairs."""
    synchronize(config.device)
    started = time.perf_counter()
    device = torch.device(config.device)
    seed = config.seed if training_seed is None else training_seed
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    ranges = upper_bounds - lower_bounds
    if np.any(ranges <= 0):
        raise ValueError("Every decision variable must have a positive range")
    normalized_x = np.clip((decisions - lower_bounds) / ranges, 0.0, 1.0)
    archive_normalized_x = torch.as_tensor(normalized_x, dtype=torch.float32, device=device)
    archive_p = torch.as_tensor(preferences, dtype=torch.float32, device=device)
    if not len(archive_normalized_x):
        raise ValueError("At least one archive solution is required")

    permutation = np.random.default_rng(seed).permutation(len(archive_normalized_x))
    if len(permutation) == 1:
        train_indices = validation_indices = permutation
        split_strategy = "shared_single_sample"
    else:
        validation_count = min(
            len(permutation) - 1,
            max(1, round(len(permutation) * config.validation_fraction)),
        )
        validation_indices = permutation[:validation_count]
        train_indices = permutation[validation_count:]
        split_strategy = "deterministic_holdout"

    train_index = torch.as_tensor(train_indices, device=device)
    validation_index = torch.as_tensor(validation_indices, device=device)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        PreferenceDataset(archive_p[train_index], archive_normalized_x[train_index]),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    validation_normalized_x = archive_normalized_x[validation_index]
    validation_p = archive_p[validation_index]

    model = ParetoSetModel(
        decisions.shape[1], n_objectives, hidden_width=config.hidden_width
    ).to(device)
    use_schedulefree = config.optimizer == "schedulefree_adamw" or (
        config.optimizer == "auto" and schedulefree is not None
    )
    resolved_optimizer = "schedulefree_adamw" if use_schedulefree else "adamw"
    if use_schedulefree:
        if schedulefree is None:
            raise RuntimeError("schedulefree_adamw requires the schedulefree package")
        optimizer = schedulefree.AdamWScheduleFree(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            warmup_steps=config.warmup_steps,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )

    history = {"epoch": [], "train_loss": [], "validation_loss": []}
    best_loss, best_epoch = float("inf"), 0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    early_stopped = False
    for epoch in range(1, config.pretrain_epochs + 1):
        model.train()
        if hasattr(optimizer, "train"):
            optimizer.train()
        squared_error, element_count = 0.0, 0
        for batch_p, batch_normalized_x in loader:
            mlp_prediction = model(batch_p)
            loss = torch.mean((mlp_prediction - batch_normalized_x) ** 2)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            squared_error += float(loss.detach().cpu()) * batch_normalized_x.numel()
            element_count += batch_normalized_x.numel()

        if hasattr(optimizer, "eval"):
            optimizer.eval()
        model.eval()
        with torch.no_grad():
            validation_loss = torch.mean(
                (model(validation_p) - validation_normalized_x) ** 2
            )
        train_loss = squared_error / element_count
        validation_value = float(validation_loss.detach().cpu())
        if not np.isfinite(train_loss) or not np.isfinite(validation_value):
            raise RuntimeError(f"Non-finite model loss at epoch {epoch}")
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_value)

        if best_loss - validation_value > config.early_stopping_min_delta:
            best_loss, best_epoch, stale_epochs = validation_value, epoch, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale_epochs += 1
        if epoch >= config.minimum_training_epochs and stale_epochs >= config.early_stopping_patience:
            early_stopped = True
            break

    synchronize(device)
    model.load_state_dict(best_state)

    fine_tune_completed = 0
    if config.fine_tune_epochs:
        fine_generator = torch.Generator().manual_seed(seed + 1)
        fine_loader = DataLoader(
            PreferenceDataset(archive_p[train_index], archive_normalized_x[train_index]),
            batch_size=config.fine_tune_batch_size,
            shuffle=True,
            generator=fine_generator,
        )
        fine_optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.fine_tune_learning_rate,
            weight_decay=config.weight_decay,
        )
        for offset in range(1, config.fine_tune_epochs + 1):
            model.train()
            squared_error, element_count = 0.0, 0
            for batch_p, batch_normalized_x in fine_loader:
                mlp_prediction = model(batch_p)
                loss = torch.mean((mlp_prediction - batch_normalized_x) ** 2)
                fine_optimizer.zero_grad()
                loss.backward()
                fine_optimizer.step()
                squared_error += float(loss.detach().cpu()) * batch_normalized_x.numel()
                element_count += batch_normalized_x.numel()

            model.eval()
            with torch.no_grad():
                validation_value = float(
                    torch.mean((model(validation_p) - validation_normalized_x) ** 2)
                    .detach()
                    .cpu()
                )
            train_loss = squared_error / element_count
            if not np.isfinite(train_loss) or not np.isfinite(validation_value):
                raise RuntimeError(f"Non-finite model loss during fine-tune epoch {offset}")
            epoch = len(history["epoch"]) + 1
            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            history["validation_loss"].append(validation_value)
            fine_tune_completed += 1
            if best_loss - validation_value > config.early_stopping_min_delta:
                best_loss, best_epoch = validation_value, epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

    synchronize(device)
    model.load_state_dict(best_state)
    if hasattr(optimizer, "eval"):
        optimizer.eval()
    model.eval()
    best_train_loss = history["train_loss"][best_epoch - 1]
    history.update(
        {
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "train_loss_at_best_epoch": best_train_loss,
            "generalization_gap_at_best_epoch": best_loss - best_train_loss,
            "epochs_trained": len(history["epoch"]),
            "main_training_epochs": len(history["epoch"]) - fine_tune_completed,
            "fine_tune_epochs_completed": fine_tune_completed,
            "fine_tune_batch_size": config.fine_tune_batch_size,
            "fine_tune_learning_rate": config.fine_tune_learning_rate,
            "main_training_early_stopped": early_stopped,
            "main_training_stop_reason": "validation_plateau" if early_stopped else "maximum_epochs_reached",
            "early_stopping_rule": "validation patience with a fixed minimum improvement",
            "interpretation": "A validation plateau does not prove a global optimum or PF completion",
            "training_time_seconds": time.perf_counter() - started,
            "train_samples": len(train_indices),
            "validation_samples": len(validation_indices),
            "split_strategy": split_strategy,
            "split_seed": seed,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "optimizer_requested": config.optimizer,
            "optimizer_resolved": resolved_optimizer,
            "fine_tune_optimizer_resolved": "adamw" if fine_tune_completed else None,
        }
    )
    return model, optimizer, history


def evaluate_model(
    model: ParetoSetModel,
    preferences: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    problem,
    device: str,
    batch_size: int = 4096,
    archive_decisions: Optional[np.ndarray] = None,
    archive_preferences: Optional[np.ndarray] = None,
    refinement_enabled: bool = True,
    refinement_candidate_neighbors: int = 64,
    refinement_branch_neighbors: int = 32,
    refinement_ridge: float = 1e-6,
    refinement_branch_ranks: Optional[np.ndarray] = None,
    refinement_maximum_branches: int = 1,
    refinement_neighborhood=None,
    query_workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate x_new for each selected direction p, then evaluate f_new = F(x_new)."""
    if not len(preferences):
        return (
            np.empty((0, len(lower_bounds))),
            np.empty((0, problem.n_obj)),
            {
                "enabled": bool(refinement_enabled),
                "strategy": "not_applied_no_queries",
                "seconds": 0.0,
                "reference_pf_used": False,
                "additional_true_evaluations": 0,
            },
        )
    lower = torch.as_tensor(lower_bounds, dtype=torch.float64, device=device)
    upper = torch.as_tensor(upper_bounds, dtype=torch.float64, device=device)
    mlp_batches = []
    with torch.no_grad():
        for start in range(0, len(preferences), batch_size):
            batch_p = torch.as_tensor(
                preferences[start : start + batch_size],
                dtype=torch.float32,
                device=device,
            )
            mlp_x = torch.clamp(model(batch_p) * (upper - lower) + lower, lower, upper)
            mlp_batches.append(mlp_x.cpu().numpy())
    mlp_decisions = np.vstack(mlp_batches)
    if refinement_enabled:
        if archive_decisions is None or archive_preferences is None:
            raise ValueError("Local refinement requires the current evaluated archive")
        x_new, refinement = refine_model_decisions(
            mlp_decisions,
            preferences,
            archive_decisions,
            archive_preferences,
            lower_bounds,
            upper_bounds,
            refinement_candidate_neighbors,
            refinement_branch_neighbors,
            refinement_ridge,
            refinement_branch_ranks,
            refinement_maximum_branches,
            refinement_neighborhood,
            query_workers,
        )
    else:
        x_new = mlp_decisions
        refinement = {
            "enabled": False,
            "strategy": "disabled",
            "seconds": 0.0,
            "reference_pf_used": False,
            "additional_true_evaluations": 0,
        }

    f_new_batches = []
    with torch.no_grad():
        for start in range(0, len(x_new), batch_size):
            x_new_batch = torch.as_tensor(
                x_new[start : start + batch_size],
                dtype=torch.float64,
                device=device,
            )
            f_new_batches.append(problem.evaluate(x_new_batch).detach().cpu().numpy())
    return x_new, np.vstack(f_new_batches), refinement
