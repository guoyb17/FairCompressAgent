"""Real compression, exact diagonal Hessians, recovery and unified evaluation.

Only the experiment entry point imports this Torch-dependent module.
"""

from collections import OrderedDict, defaultdict
from copy import deepcopy
from pathlib import Path
import csv
import gc
import math
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from ..data import FitzpatrickDataset, _read_manifest, read_splits
from ..evaluation import load_model
from ..metrics import calculate_metrics
from .protocol import file_hash, digest


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    # Match the accepted baseline's default cuDNN arithmetic. Tensors and SGD
    # remain FP32; classifier GEMMs use IEEE FP32 and no AMP is enabled.
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("highest")


def base_model(path):
    original = load_model(path)
    # Explicit Flatten and Sequential containers are supported by BackPACK.
    model = nn.Sequential(OrderedDict(features=original.features, avgpool=original.avgpool,
                                     flatten=nn.Flatten(), classifier=original.classifier))
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
    return model.eval()


def stratified_scoring(samples, seed, per_group=256):
    """One per available class, then largest-remainder allocation over remaining counts."""
    rng = np.random.default_rng(seed)
    selected = {}
    for group in (0, 1):
        classes = defaultdict(list)
        for index, sample in enumerate(samples):
            if sample.group == group:
                classes[sample.target].append(index)
        if per_group < len(classes) or per_group > sum(map(len, classes.values())):
            raise ValueError("Scoring quota must cover every existing group class and fit its sample count.")
        keys = sorted(classes)
        remaining = np.array([len(classes[k]) - 1 for k in keys], dtype=np.int64)
        slots = per_group - len(keys)
        exact = remaining * (slots / max(1, remaining.sum()))
        extra = np.floor(exact).astype(int)
        for i in sorted(range(len(keys)), key=lambda i: (-(exact[i] - extra[i]), keys[i]))[:slots - int(extra.sum())]:
            extra[i] += 1
        indices = []
        for k, n in zip(keys, extra + 1, strict=True):
            indices.extend(rng.choice(classes[k], size=int(n), replace=False).tolist())
        rng.shuffle(indices)
        selected[group] = [samples[i] for i in indices]
    return selected


class LabeledDataset(FitzpatrickDataset):
    def __init__(self, samples, image_dir, training=False):
        super().__init__(samples, image_dir)
        if training:
            self.transform = transforms.Compose([
                transforms.Resize(128, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
                transforms.RandomCrop(112), transforms.RandomHorizontalFlip(0.5), transforms.ToTensor(),
            ])

    def __getitem__(self, index):
        tensor, _ = super().__getitem__(index)
        return tensor, self.samples[index].target


def exact_hessian(model, batches, names, device="cpu", progress=None):
    """Sample-weighted mean Hessian diagonal of mean cross entropy in eval mode.

    BackPACK propagates the signed Hessian, including activation residuals;
    no GGN/Fisher/gradient-square approximation is substituted.
    """
    from backpack import backpack, extend
    from backpack.extensions import DiagHessian
    scoring = deepcopy(model).to(device).eval()
    wanted = set(names)
    for name, parameter in scoring.named_parameters():
        parameter.requires_grad_(name in wanted)
    scoring = extend(scoring)
    criterion = extend(nn.CrossEntropyLoss(reduction="mean"))
    parameters = dict(scoring.named_parameters())
    if wanted - parameters.keys():
        raise ValueError(f"Unknown Hessian parameter names: {sorted(wanted - parameters.keys())}")
    totals = {name: torch.zeros_like(parameters[name], dtype=torch.float64, device="cpu") for name in names}
    count = 0
    for inputs, targets in batches:
        n = len(targets)
        scoring.zero_grad(set_to_none=True)
        logits = scoring(inputs.to(device))
        loss = criterion(logits, targets.to(device))
        if not torch.isfinite(loss):
            raise ValueError("Non-finite scoring loss.")
        with backpack(DiagHessian()):
            loss.backward()
        for name in names:
            diagonal = parameters[name].diag_h.detach()
            if not torch.isfinite(diagonal).all():
                raise ValueError(f"Non-finite exact Hessian in {name}.")
            totals[name].add_(diagonal.to(device="cpu", dtype=torch.float64), alpha=n)
            del parameters[name].diag_h
        count += n
        if progress:
            progress(count)
    if not count:
        raise ValueError("Empty Hessian scoring set.")
    del scoring, parameters, criterion
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return {name: value.div_(count) for name, value in totals.items()}


def stable_lowest(scores, eligible, count):
    """Exactly count entries, lowest score first; ties use the flattened index."""
    flat = scores.detach().reshape(-1).cpu()
    indices = torch.where(eligible.reshape(-1).cpu())[0]
    if not 0 <= count <= len(indices):
        raise ValueError("Selection count exceeds eligible weights.")
    result = torch.zeros(flat.shape, dtype=torch.bool)
    if count:
        values = flat[indices]
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite selection scores.")
        threshold = values.kthvalue(count).values
        lower = indices[values < threshold]
        ties = indices[values == threshold][:count - len(lower)]
        result[lower] = True
        result[ties] = True
    return result.reshape(scores.shape)


def power_of_two(weights):
    result = torch.zeros_like(weights)
    nonzero = weights != 0
    result[nonzero] = torch.sign(weights[nonzero]) * torch.exp2(torch.round(torch.log2(weights[nonzero].abs())))
    if not torch.isfinite(result).all():
        raise ValueError("Power-of-two mapping produced a non-finite value.")
    return result


def enforce(model, constraints, optimizer=None):
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, rule in constraints.items():
            parameter = parameters[name]
            mask = rule["frozen"].to(parameter.device)
            values = rule["values"].to(parameter.device)
            parameter[mask] = values[mask]
            if parameter.grad is not None:
                parameter.grad[mask] = 0
            if optimizer is not None:
                momentum = optimizer.state.get(parameter, {}).get("momentum_buffer")
                if momentum is not None:
                    momentum[mask] = 0


def select_weights(model, hessians, targets, method, fraction, beta, constraints):
    records = []
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name in targets:
            weight = parameters[name].detach().cpu()
            rule = constraints.setdefault(name, {
                "frozen": torch.zeros_like(weight, dtype=torch.bool), "values": torch.zeros_like(weight),
                "pruned": torch.zeros_like(weight, dtype=torch.bool), "quantized": torch.zeros_like(weight, dtype=torch.bool)})
            curvature = hessians[0][name] - beta * hessians[1][name]
            delta = -weight if method == "P" else power_of_two(weight) - weight
            score = 0.5 * delta.double().square() * curvature
            category = "pruned" if method == "P" else "quantized"
            denominator = weight.numel() if method == "P" else int((~rule["pruned"]).sum())
            total = math.floor(fraction * denominator)
            count = total - int(rule[category].sum())
            selected = stable_lowest(score, ~rule["frozen"], count)
            new_values = torch.zeros_like(weight) if method == "P" else power_of_two(weight)
            rule[category] |= selected
            rule["frozen"] |= selected
            rule["values"][selected] = new_values[selected]
            records.append({"parameter": name, "operator": method, "cumulative_selected": total,
                            "new_selected": count, "denominator": denominator, "fraction": fraction,
                            "score": "0.5 * delta_weight_squared * (H_Light - beta * H_Dark)",
                            "tie_break": "ascending flattened index"})
    enforce(model, constraints)
    return records


def factorize(model, targets, rank):
    """Exact (non-randomized) SVD in manuscript W[in,out] coordinates."""
    info = {}
    for name in targets:
        layer = model.get_submodule(name)
        if not isinstance(layer, nn.Linear) or rank > min(layer.weight.shape):
            raise ValueError(f"Invalid factorization target or rank: {name}.")
        weight = layer.weight.detach().cpu().double().T.contiguous()
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        u, s, vh = u[:, :rank].float(), s[:rank].float(), vh[:rank, :].float()
        left = nn.Linear(layer.in_features, rank, bias=False)
        scale = nn.Linear(rank, rank, bias=False)
        right = nn.Linear(rank, layer.out_features, bias=layer.bias is not None)
        with torch.no_grad():
            left.weight.copy_(u.T)
            scale.weight.copy_(torch.diag(s))
            right.weight.copy_(vh.T)
            if layer.bias is not None:
                right.bias.copy_(layer.bias.detach().cpu())
        scale.weight.requires_grad_(False)
        model.set_submodule(name, nn.Sequential(OrderedDict(left=left, scale=scale, right=right)))
        info[name] = {"rank": rank, "input": layer.in_features, "output": layer.out_features,
                      "singular_values": s, "coordinates": "W[in,out]=U @ diag(S) @ Vh"}
    return info


def sparsify_factors(model, hessians, factor_info, beta, constraints, sr=0.2, rr=0.5):
    records = []
    for name, info in factor_info.items():
        layer = model.get_submodule(name)
        start = math.floor(rr * info["rank"])
        for side in ("left", "right"):
            key = f"{name}.{side}.weight"
            weight = getattr(layer, side).weight.detach().cpu()
            score = 0.5 * weight.double().square() * (hessians[0][key] - beta * hessians[1][key])
            tail_scores = score[start:, :].sum(0) if side == "left" else score[:, start:].sum(1)
            selected = stable_lowest(tail_scores, torch.ones_like(tail_scores, dtype=torch.bool), math.floor(sr * tail_scores.numel()))
            mask = torch.zeros_like(weight, dtype=torch.bool)
            if side == "left":
                mask[start:, selected] = True
            else:
                mask[selected, start:] = True
            constraints[key] = {"frozen": mask, "values": torch.zeros_like(weight),
                                "pruned": mask.clone(), "quantized": torch.zeros_like(mask)}
            records.append({"parameter": key, "operator": "L", "sparse_rows_or_columns": int(selected.sum()),
                            "retained_prefix": start, "zeroed_weights": int(mask.sum()), "score_aggregation": "tail sum"})
        with torch.no_grad():
            layer.right.weight.mul_(info["singular_values"].to(layer.right.weight.device).unsqueeze(0))
        model.set_submodule(name, nn.Sequential(OrderedDict(left=layer.left, right=layer.right)))
    enforce(model, constraints)
    return records


def representation(model, constraints=None):
    parameters = list(model.parameters())
    buffers = list(model.buffers())
    quantized = sum(int(rule["quantized"].sum()) for rule in (constraints or {}).values())
    count = sum(p.numel() for p in parameters)
    return {"inference_bytes": sum(p.numel() * p.element_size() for p in parameters + buffers),
            "parameter_count": count, "nonzero_count": sum(int(torch.count_nonzero(p)) for p in parameters),
            "quantized_count": quantized, "quantized_parameter_fraction": quantized / count,
            "scope": "actual dense FP32 inference parameter and buffer tensors; excludes training masks, optimizer and file headers",
            "hardware_latency_ms": None, "hardware_energy_mj": None}


def save_model(path, model, constraints, recipe, seed):
    factors = {name: {"input": layer.left.in_features, "rank": layer.left.out_features,
                      "output": layer.right.out_features, "bias": layer.right.bias is not None}
               for name, layer in model.named_modules() if isinstance(layer, nn.Sequential) and hasattr(layer, "left")}
    payload = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "factors": factors, "constraints": constraints, "recipe": recipe.model_dump(), "seed": seed,
               "format_version": 1}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def reload_model(path, baseline_path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = base_model(baseline_path)
    for name, shape in payload["factors"].items():
        model.set_submodule(name, nn.Sequential(OrderedDict(
            left=nn.Linear(shape["input"], shape["rank"], bias=False),
            right=nn.Linear(shape["rank"], shape["output"], bias=shape["bias"]))))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval(), payload["constraints"]


class Engine:
    def __init__(self, config, store):
        self.config, self.store = config, store
        frozen = store.root / "frozen.json"
        if frozen.exists():
            expected = store.load("frozen.json").get("implementation_sha256", {}).get("engine.py")
            if expected and expected != file_hash(__file__):
                raise ValueError("The model execution implementation changed after freezing. A new protocol/run is required.")
        torch.set_num_threads(config.cpu_threads)
        self.device = config.device
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable.")
        self.train, self.validation, self.classes = read_splits(config.dataset_dir)
        if len(self.train) != 9917 or len(self.validation) != 3306:
            raise ValueError("Manifest counts differ from the approved fixed split.")
        self.image_dir = config.dataset_dir / "dataset_images"

    def loader(self, samples, training=False, scoring=False, seed=0):
        return DataLoader(LabeledDataset(samples, self.image_dir, training),
            batch_size=self.config.scoring_batch if scoring else self.config.batch_size,
            shuffle=training, num_workers=self.config.workers, pin_memory=self.device == "cuda",
            generator=torch.Generator().manual_seed(seed))

    def scoring_sets(self, seed):
        samples = stratified_scoring(self.train, seed, self.config.scoring_per_group)
        manifest = {str(g): [{"id": s.sample_id, "target": s.target, "group": s.group} for s in group] for g, group in samples.items()}
        self.store.save(f"scoring/seed-{seed}.json", {"seed": seed, "manifest": manifest, "sha256": digest(manifest)})
        return samples

    def score(self, model, names, samples):
        hessians = {}
        for group in (0, 1):
            self.store.check_budget()
            print(f"    exact Hessian group={group} parameters={len(names)} samples={len(samples[group])}", flush=True)
            hessians[group] = exact_hessian(model, self.loader(samples[group], scoring=True), names, self.device,
                progress=lambda _: self.store.check_budget())
        return hessians

    def recover(self, model, constraints, epochs, seed):
        seed_all(seed)
        model.to(self.device).train()
        for rule in constraints.values():
            for key, value in rule.items():
                rule[key] = value.to(self.device)
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        optimizer = torch.optim.SGD(model.parameters(), lr=self.config.learning_rate, momentum=self.config.momentum, weight_decay=0)
        losses = []
        for epoch in range(epochs):
            total, count = 0., 0
            for inputs, targets in self.loader(self.train, training=True, seed=seed + epoch):
                self.store.check_budget()
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs.to(self.device))
                loss = nn.functional.cross_entropy(logits, targets.to(self.device))
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite recovery loss.")
                loss.backward()
                enforce(model, constraints, optimizer)
                optimizer.step()
                enforce(model, constraints, optimizer)
                total += loss.item() * len(targets)
                count += len(targets)
            losses.append(total / count)
            print(f"    recovery epoch={epoch + 1}/{epochs} loss={losses[-1]:.6f}", flush=True)
        model.eval().cpu()
        for rule in constraints.values():
            for key, value in rule.items():
                rule[key] = value.cpu()
        del optimizer
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return losses

    def evaluate(self, model, split, directory, constraints=None):
        if split == "validation":
            samples = self.validation
        elif split == "test":
            samples = _read_manifest(self.config.dataset_dir / self.config.test_manifest, 114)
            if any(s.label != self.classes[s.target] for s in samples):
                raise ValueError("Test labels disagree with the fixed training mapping.")
            other = {s.sample_id for s in self.train + self.validation}
            if other & {s.sample_id for s in samples}:
                raise ValueError("Test IDs overlap training or validation.")
        else:
            raise ValueError("Evaluation requires explicit validation or test split.")
        started = time.perf_counter()
        model.to(self.device).eval()
        predicted = []
        with torch.inference_mode():
            for inputs, _ in self.loader(samples):
                self.store.check_budget()
                logits = model(inputs.to(self.device))
                if logits.shape[1] != 114 or not torch.isfinite(logits).all():
                    raise ValueError("Invalid evaluation logits.")
                predicted.extend(logits.argmax(1).cpu().tolist())
        metrics = calculate_metrics(np.array([s.target for s in samples]), np.array(predicted),
                                    np.array([s.group for s in samples]), 114)
        model.cpu()
        cost = representation(model, constraints)
        path = self.store.root / directory
        path.mkdir(parents=True, exist_ok=True)
        with (path / f"{split}-predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample_id", "target", "prediction", "group"])
            writer.writerows((s.sample_id, s.target, p, s.group) for s, p in zip(samples, predicted, strict=True))
        result = {"kind": "measured_evaluation", "split": split, "samples": len(samples), "metrics": metrics,
                  "cost": cost, "seconds": time.perf_counter() - started,
                  "timing_scope": "evaluation including data loading, transfers and metrics; not deployment latency"}
        self.store.save(f"{directory}/{split}.json", result)
        return result

    def candidate(self, recipe, seed, namespace="bank", force=False):
        relative = f"{namespace}/seed-{seed}/{recipe.id}"
        summary_path = self.store.root / relative / "result.json"
        if summary_path.is_file() and not force:
            existing = self.store.load(f"{relative}/result.json")
            if existing["status"] == "completed":
                return existing
        if force and summary_path.exists():
            raise ValueError("Online execution needs a fresh output namespace; existing results cannot be overwritten.")
        result = {"candidate_id": recipe.id, "recipe": recipe.public(), "seed": seed, "status": "running",
                  "kind": "measured_candidate", "directory": relative, "steps": []}
        result["provenance"] = {"implementation_sha256": file_hash(__file__), "protocol_reference": "protocol.json",
                                "scoring_manifest_reference": f"scoring/seed-{seed}.json",
                                "parent": "fixed_initial_checkpoint", "validation_manifest": "all_val.csv"}
        self.store.save(f"{relative}/result.json", result)
        try:
            with self.store.model_job(f"{namespace}/{seed}/{recipe.id}") as ledger:
                seed_all(seed)
                if self.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                model = base_model(self.config.checkpoint)
                constraints = {}
                samples = self.scoring_sets(seed)
                if recipe.method in ("P", "Q"):
                    stages = [(recipe.method, recipe.fraction/2, 1), (recipe.method, recipe.fraction, 1)]
                elif recipe.method == "L":
                    stages = [("L", None, 2)]
                else:
                    stages = [(recipe.method[0], recipe.fraction, 1), ("Q", recipe.fraction, 1)]
                for index, (operator, fraction, epochs) in enumerate(stages):
                    step = {"operator": operator, "index": index + 1, "timing": {}}
                    start = time.perf_counter()
                    if operator == "L":
                        info = factorize(model, recipe.targets, recipe.rank)
                        step["timing"]["svd"] = time.perf_counter() - start
                        names = [f"{name}.{side}.weight" for name in recipe.targets for side in ("left", "right")]
                    else:
                        names = []
                        for name in recipe.targets:
                            layer = model.get_submodule(name)
                            names.extend([f"{name}.{side}.weight" for side in ("left", "right")] if hasattr(layer, "left") else [name + ".weight"])
                    start = time.perf_counter()
                    hessians = self.score(model, names, samples)
                    step["timing"]["scoring"] = time.perf_counter() - start
                    start = time.perf_counter()
                    if operator == "L":
                        step["transformation"] = sparsify_factors(model, hessians, info, recipe.beta, constraints)
                    else:
                        step["transformation"] = select_weights(model, hessians, names, operator, fraction, recipe.beta, constraints)
                    del hessians
                    gc.collect()
                    step["timing"]["selection"] = time.perf_counter() - start
                    start = time.perf_counter()
                    step["recovery_losses"] = self.recover(model, constraints, epochs, seed + index * 100)
                    step["timing"]["recovery"] = time.perf_counter() - start
                    result["steps"].append(step)
                    self.store.save(f"{relative}/result.json", result)
                evaluation = self.evaluate(model, "validation", relative, constraints)
                save_model(self.store.root / relative / "model.pt", model, constraints, recipe, seed)
                result.update(status="completed", metrics={k: evaluation["metrics"][k] for k in ("p_avg", "eopp1", "unknown_group_samples")},
                              cost=evaluation["cost"], evaluation_seconds=evaluation["seconds"],
                              checkpoint="model.pt", checkpoint_sha256=file_hash(self.store.root / relative / "model.pt"),
                              peak_cuda_bytes=torch.cuda.max_memory_allocated() if self.device == "cuda" else 0)
                result["metrics"]["overall_accuracy"] = evaluation["metrics"]["overall"]["accuracy"]
                result["metrics"]["eopp1_coverage"] = len(evaluation["metrics"]["eopp1_class_ids"])
                del model, constraints
                gc.collect()
                if self.device == "cuda":
                    torch.cuda.empty_cache()
            result["model_seconds"] = ledger["seconds"]
        except BaseException as error:
            result.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
            if "ledger" in locals():
                result["model_seconds"] = ledger.get("seconds", time.time() - ledger["started_unix"])
            self.store.save(f"{relative}/result.json", result)
            raise
        self.store.save(f"{relative}/result.json", result)
        print(f"Completed {recipe.id}: P_avg={result['metrics']['p_avg']:.6f}, EOpp1={result['metrics']['eopp1']:.6f}, seconds={result['model_seconds']:.1f}", flush=True)
        return result
