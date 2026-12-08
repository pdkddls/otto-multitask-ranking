from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import TASKS, binary_metrics, multi_objective_metrics


def _run_grouped_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    task_weights: list[float],
    pos_weights: list[float],
    return_logits: bool = False,
) -> tuple[float, dict[str, np.ndarray], list[np.ndarray]]:
    """Train/evaluate a request-level model with padded candidate groups."""
    training = optimizer is not None
    model.train(training)
    criteria = [
        nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w, dtype=torch.float32, device=device))
        for w in pos_weights
    ]
    total_loss = 0.0
    valid_count = 0
    pred_store = {task: [] for task in TASKS}
    row_store: list[np.ndarray] = []
    label_store: list[np.ndarray] = []

    for batch in loader:
        candidate = batch["candidate"].to(device)
        history_items = batch["history_items"].to(device)
        history_types = batch["history_types"].to(device)
        dense = batch["dense"].to(device)
        labels = batch["labels"].to(device)
        candidate_mask = batch["candidate_mask"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(
                candidate,
                history_items,
                history_types,
                dense,
                candidate_mask=candidate_mask,
                history_time_gaps=batch["history_time_gaps"].to(device),
            )
            losses = [
                task_weights[i]
                * criteria[i](logits[task][candidate_mask], labels[:, :, i][candidate_mask])
                for i, task in enumerate(TASKS)
            ]
            loss = sum(losses)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite grouped ranking loss; check inputs and attention masks")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
                optimizer.step()
        count = int(candidate_mask.sum().item())
        total_loss += float(loss.item()) * count
        valid_count += count
        if not training:
            row_store.append(batch["row_idx"].to(device)[candidate_mask].cpu().numpy())
            label_store.append(labels[candidate_mask].detach().cpu().numpy())
            for task in TASKS:
                scores = logits[task][candidate_mask]
                pred_store[task].append(
                    (scores if return_logits else torch.sigmoid(scores)).detach().cpu().numpy()
                )

    if not row_store:
        empty = {task: np.empty(0, dtype=np.float32) for task in TASKS}
        return total_loss / max(valid_count, 1), empty, [np.empty((0, len(TASKS)), dtype=np.float32)]
    order = np.argsort(np.concatenate(row_store))
    labels_np = np.concatenate(label_store, axis=0)[order]
    predictions = {
        task: np.concatenate(pred_store[task], axis=0)[order]
        for task in TASKS
    }
    return total_loss / max(valid_count, 1), predictions, [labels_np]


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    task_weights: list[float],
    pos_weights: list[float],
    return_logits: bool = False,
) -> tuple[float, dict[str, list[float] | np.ndarray], list[np.ndarray]]:
    if getattr(loader.dataset, "is_grouped", False):
        return _run_grouped_epoch(
            model,
            loader,
            device,
            optimizer,
            task_weights,
            pos_weights,
            return_logits=return_logits,
        )
    training = optimizer is not None
    model.train(training)
    criteria = [
        nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w, dtype=torch.float32, device=device))
        for w in pos_weights
    ]
    total_loss = 0.0
    pred_store = {task: [] for task in TASKS}
    label_store: list[np.ndarray] = []
    row_store: list[np.ndarray] = []

    for batch in loader:
        candidate = batch["candidate"].to(device)
        history_items = batch["history_items"].to(device)
        history_types = batch["history_types"].to(device)
        dense = batch["dense"].to(device)
        labels = batch["labels"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(candidate, history_items, history_types, dense)
            loss = sum(
                task_weights[i] * criteria[i](logits[task], labels[:, i])
                for i, task in enumerate(TASKS)
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite ranking loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
                optimizer.step()
        total_loss += float(loss.item()) * len(labels)
        if not training:
            for task in TASKS:
                scores = logits[task] if return_logits else torch.sigmoid(logits[task])
                pred_store[task].append(scores.detach().cpu().numpy())
            label_store.append(labels.detach().cpu().numpy())
            row_store.append(batch["row_idx"].numpy())
    labels_np = np.concatenate(label_store, axis=0) if label_store else np.empty((0, 3))
    if row_store:
        order = np.argsort(np.concatenate(row_store))
        labels_np = labels_np[order]
        pred_store = {task: np.concatenate(values)[order] for task, values in pred_store.items()}
    return total_loss / max(len(loader.dataset), 1), pred_store, [labels_np]


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    task_weights: list[float],
    patience: int = 2,
    device: str | None = None,
    validation_truth: dict[int, dict[str, set[int]]] | None = None,
    selection_metric: str = "val_loss",
    selection_topk: int = 20,
) -> tuple[nn.Module, dict[str, Any]]:
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if len(train_loader.dataset) == 0 or len(val_loader.dataset) == 0:
        raise ValueError("Training and validation candidate sets must be non-empty")
    if len(task_weights) != len(TASKS) or any(w < 0 for w in task_weights) or sum(task_weights) <= 0:
        raise ValueError("task_weights must contain three non-negative weights with positive sum")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    train_labels = np.asarray(train_loader.dataset.labels, dtype=np.float32)
    positives = train_labels.sum(axis=0)
    negatives = len(train_labels) - positives
    pos_weights = np.clip(negatives / np.maximum(positives, 1.0), 1.0, 30.0).tolist()
    selection_metric = selection_metric.lower()
    if selection_metric not in {"val_loss", "weighted_recall"}:
        raise ValueError("selection_metric must be 'val_loss' or 'weighted_recall'")
    if selection_metric == "weighted_recall" and validation_truth is None:
        raise ValueError("validation_truth is required for weighted_recall early stopping")
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf") if selection_metric == "val_loss" else float("-inf")
    bad_epochs = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, _, _ = _run_epoch(model, train_loader, dev, optimizer, task_weights, pos_weights)
        train_seconds = time.perf_counter() - epoch_start
        val_loss, val_logits, val_labels_store = _run_epoch(
            model, val_loader, dev, None, task_weights, pos_weights, return_logits=True,
        )
        val_preds = {
            task: torch.sigmoid(torch.as_tensor(val_logits[task])).numpy() for task in TASKS
        }
        val_labels = val_labels_store[0]
        metrics = {
            task: binary_metrics(val_labels[:, i], val_preds[task], np.asarray(val_logits[task]))
            for i, task in enumerate(TASKS)
        }
        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "metrics": metrics}
        record["train_seconds"] = train_seconds
        record["train_candidates_per_second"] = len(train_loader.dataset.labels) / max(train_seconds, 1e-9)
        if selection_metric == "weighted_recall":
            validation_frame = val_loader.dataset.frame[["session", "aid"]].copy()
            for task in TASKS:
                validation_frame[f"p_{task}"] = np.asarray(val_preds[task], dtype=float)
                validation_frame[f"logit_{task}"] = np.asarray(val_logits[task], dtype=float)
            ranking_metrics = multi_objective_metrics(
                validation_frame, validation_truth, selection_topk, prefix="val_"
            )
            record["validation_ranking_metrics"] = ranking_metrics
            selection_value = float(ranking_metrics[f"val_weighted_recall@{selection_topk}"])
            record["selection_metric"] = "weighted_recall"
            record["selection_value"] = selection_value
            improved = selection_value > best_val + 1e-8
        else:
            selection_value = float(val_loss)
            record["selection_metric"] = "val_loss"
            record["selection_value"] = selection_value
            improved = selection_value < best_val - 1e-6
        if not np.isfinite(selection_value):
            raise FloatingPointError("Validation selection metric is non-finite")
        history.append(record)
        if improved:
            best_val = selection_value
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    total_parameters = sum(p.numel() for p in model.parameters())
    embedding_parameters = sum(
        p.numel() for module in model.modules() if isinstance(module, nn.Embedding)
        for p in module.parameters(recurse=False)
    )
    item_embedding = getattr(model, "item_embedding", None)
    item_embedding_parameters = (
        item_embedding.weight.numel() if isinstance(item_embedding, nn.Embedding) else 0
    )
    return model, {
        "model_class": type(model).__name__,
        "ranking_score": "raw_task_logit",
        "ranking_tie_break": "aid_ascending",
        "total_parameters": total_parameters,
        "embedding_parameters": embedding_parameters,
        "non_embedding_parameters": total_parameters - embedding_parameters,
        "item_embedding_parameters": item_embedding_parameters,
        "non_item_embedding_parameters": total_parameters - item_embedding_parameters,
        "device": str(dev),
        "selection_metric": selection_metric,
        "best_selection_value": best_val,
        "best_val_loss": min(float(r["val_loss"]) for r in history) if history else float("nan"),
        "pos_weights": dict(zip(TASKS, pos_weights)),
        "history": history,
    }


def predict_model(
    model: nn.Module,
    loader: DataLoader,
    device: str | None = None,
    return_logits: bool = False,
) -> dict[str, np.ndarray]:
    """Return probabilities by default; ranking callers must request logits."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(dev)
    model.eval()
    if getattr(loader.dataset, "is_grouped", False):
        stores = {task: [] for task in TASKS}
        row_indices: list[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                candidate_mask = batch["candidate_mask"].to(dev)
                logits = model(
                    batch["candidate"].to(dev),
                    batch["history_items"].to(dev),
                    batch["history_types"].to(dev),
                    batch["dense"].to(dev),
                    candidate_mask=candidate_mask,
                    history_time_gaps=batch["history_time_gaps"].to(dev),
                )
                row_indices.append(batch["row_idx"].to(dev)[candidate_mask].cpu().numpy())
                for task in TASKS:
                    scores = logits[task][candidate_mask]
                    if not torch.isfinite(scores).all():
                        raise FloatingPointError(f"Non-finite inference logits for {task}")
                    stores[task].append(
                        (scores if return_logits else torch.sigmoid(scores)).cpu().numpy()
                    )
        if not row_indices:
            return {task: np.empty(0, dtype=np.float32) for task in TASKS}
        order = np.argsort(np.concatenate(row_indices))
        return {
            task: np.concatenate(stores[task], axis=0)[order]
            for task in TASKS
        }
    store = {task: [] for task in TASKS}
    row_indices: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch["candidate"].to(dev),
                batch["history_items"].to(dev),
                batch["history_types"].to(dev),
                batch["dense"].to(dev),
            )
            for task in TASKS:
                scores = logits[task]
                if not torch.isfinite(scores).all():
                    raise FloatingPointError(f"Non-finite inference logits for {task}")
                scores = scores if return_logits else torch.sigmoid(scores)
                store[task].append(scores.cpu().numpy())
            row_indices.append(batch["row_idx"].numpy())
    if not row_indices:
        return {task: np.empty(0, dtype=np.float32) for task in TASKS}
    order = np.argsort(np.concatenate(row_indices))
    return {task: np.concatenate(values)[order] for task, values in store.items()}
