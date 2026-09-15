"""Baseline-only inference and representation profiling."""

import time
import platform
import pickle
import os
from pathlib import PureWindowsPath
from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
import torchvision

from .data import FitzpatrickDataset, read_splits
from .metrics import calculate_metrics
from .schemas import Evidence, LayerProfile, Prediction, TaskSpec


def load_model(checkpoint):
    try:
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError(f"Cannot load checkpoint with weights_only=True: {error}") from error
    if not isinstance(weights, dict):
        raise ValueError("Checkpoint must be a state dict or a dictionary containing state_dict.")
    state = weights.get("state_dict", weights)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Checkpoint state_dict must contain named tensors only.")
    with torch.device("meta"):
        model = models.vgg11(weights=None, num_classes=114, init_weights=False)
        model.avgpool = nn.AvgPool2d((1, 1))
        model.classifier[0] = nn.Linear(512 * 3 * 3, 4096)
    try:
        model.load_state_dict(state, strict=True, assign=True)
    except RuntimeError as error:
        raise ValueError(f"Checkpoint does not match VGG-11/112 with 114 classes: {error}") from error
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("This baseline profile expects an FP32 checkpoint.")
    return model.eval()


def profile_layers(model) -> list[LayerProfile]:
    layers = []
    for name, module in model.named_modules():
        parameters = list(module.parameters(recurse=False))
        if not parameters:
            continue
        layers.append(LayerProfile(
            name=name,
            kind=type(module).__name__,
            weight_shape=list(module.weight.shape),
            parameter_count=sum(p.numel() for p in parameters),
            nonzero_count=sum(int(torch.count_nonzero(p)) for p in parameters),
            parameter_bytes=sum(p.numel() * p.element_size() for p in parameters),
        ))
    return layers


def evaluate_baseline(task: TaskSpec, progress: Callable[[int, int], None] | None = None) -> Evidence:
    started = time.perf_counter()
    if os.name != "nt" and any(PureWindowsPath(str(path)).drive for path in (task.dataset_dir, task.checkpoint)):
        raise ValueError("Saved dataset/checkpoint paths belong to Windows. Reconfigure them with /setup before evaluating here.")
    task = task.model_copy(update={"dataset_dir": task.dataset_dir.expanduser().resolve(),
                                   "checkpoint": task.checkpoint.expanduser().resolve()})
    if not task.dataset_dir.is_dir() or not task.checkpoint.is_file():
        raise ValueError("Dataset directory or checkpoint is missing. Reconfigure local paths with /setup.")
    train, samples, class_names = read_splits(task.dataset_dir, task.num_classes)
    device = task.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; select cpu or auto.")
    model = load_model(task.checkpoint)
    layers = profile_layers(model)
    model = model.to(device)
    loader = DataLoader(
        FitzpatrickDataset(samples, task.dataset_dir / "dataset_images"),
        batch_size=task.batch_size, shuffle=False, num_workers=task.workers,
        pin_memory=device == "cuda",
    )
    prediction = np.empty(len(samples), dtype=np.int64)
    inference_started = time.perf_counter()
    with torch.inference_mode():
        done = 0
        for batch, indices in loader:
            logits = model(batch.to(device, non_blocking=device == "cuda"))
            if logits.shape != (len(indices), task.num_classes) or not torch.isfinite(logits).all():
                raise ValueError("Model returned invalid logits; baseline evaluation stopped.")
            prediction[indices.numpy()] = logits.argmax(dim=1).cpu().numpy()
            done += len(indices)
            if progress:
                progress(done, len(samples))
    inference_seconds = time.perf_counter() - inference_started
    target = np.array([s.target for s in samples], dtype=np.int64)
    groups = np.array([s.group for s in samples], dtype=np.int64)
    metrics = calculate_metrics(target, prediction, groups, task.num_classes)
    return Evidence(
        train_samples=len(train), validation_samples=len(samples), class_names=class_names,
        metrics=metrics, layers=layers, architecture=str(model),
        costs={
            "parameter_count": sum(layer.parameter_count for layer in layers),
            "nonzero_count": sum(layer.nonzero_count for layer in layers),
            "parameter_bytes": sum(layer.parameter_bytes for layer in layers),
            "representation": "dense FP32 parameter tensors",
            "provenance": "measured tensor shapes, dtypes and values",
            "storage_scope": "parameter tensors only; excludes file headers, buffers, activations and allocator overhead",
            "hardware_latency_ms": None,
            "hardware_energy_mj": None,
        },
        evaluation={
            "device": device, "batch_size": task.batch_size, "workers": task.workers,
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "python_version": platform.python_version(),
            "cuda_runtime": torch.version.cuda,
            "device_name": torch.cuda.get_device_name() if device == "cuda" else platform.processor(),
            "wall_seconds": time.perf_counter() - started,
            "inference_loop_seconds": inference_seconds,
            "timing_scope": "includes data loading and transfers; not a deployment latency benchmark",
        },
        predictions=[
            Prediction(sample_id=s.sample_id, target=s.target, prediction=int(p), group=s.group)
            for s, p in zip(samples, prediction, strict=True)
        ],
    )
