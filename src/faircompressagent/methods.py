"""Planning metadata and the deliberately unimplemented compression boundary."""

from dataclasses import dataclass
from typing import Any

from .schemas import Evidence, Plan


@dataclass(frozen=True)
class MethodSpec:
    name: str
    title: str
    description: str
    layer_types: tuple[str, ...]
    requirements: tuple[str, ...]
    execution_available: bool = False

    def apply(self, model: Any, data_context: Any, parameters: Any) -> Any:
        """Future operators return a new model representation, never measured metrics."""
        raise NotImplementedError(
            f"{self.title} is available for planning only; compression execution is not implemented."
        )


METHODS = {
    "fairprune": MethodSpec(
        "fairprune", "FairPrune",
        "Progressive deletion ranked by 0.5 * weight^2 * (h_under - beta * h_better).",
        ("Conv2d", "Linear"),
        ("Estimate group curvature on fixed training scoring subsets.",
         "Keep cumulative masks through all later recovery steps."),
    ),
    "fairquantize": MethodSpec(
        "fairquantize", "FairQuantize",
        "Incremental finite power-of-two quantization using 0.5 * (Q(weight)-weight)^2 * the group curvature difference.",
        ("Conv2d", "Linear"),
        ("Calibrate the power-of-two codebook on training data.",
         "Freeze selected weights and recover the remaining weights.",
         "Preserve pre-existing zero masks; quantization fractions refer to eligible weights.",
         "Power-of-two values in FP32 tensors alone do not reduce stored bytes."),
    ),
    "fairlrf": MethodSpec(
        "fairlrf", "FairLRF",
        "Truncated SVD, then sparsify factor tails ranked by 0.5 * theta^2 * (h_under - beta * h_better) in factor coordinates.",
        ("Linear",),
        ("Use the manuscript quadratic score in current factor coordinates, not the log variant.",
         "retain_fraction sets floor(retain_fraction * rank) preserved prefix entries.",
         "Keep two executable linear maps, absorb singular values on one side, and retain one output bias.",
         "Quantization after factorization requires fresh factor-coordinate scoring and preserved masks."),
    ),
}

RECIPES = {
    ("fairprune",), ("fairquantize",), ("fairlrf",),
    ("fairprune", "fairquantize"), ("fairlrf", "fairquantize"),
}


def catalogue() -> dict:
    return {
        "methods": [
            {
                "name": method.name, "title": method.title,
                "description": method.description, "layer_types": method.layer_types,
                "requirements": method.requirements,
                "execution_available": method.execution_available,
            }
            for method in METHODS.values()
        ],
        "recipes": [list(recipe) for recipe in sorted(RECIPES)],
        "composition": (
            "Layer names identify logical baseline layers. In L -> Q, factorized targets map to their factors; "
            "other targets retain their original coordinates. Recompute scores on the current representation "
            "and preserve all earlier zero masks."
        ),
        "status": "Baseline evaluation is implemented. All compression recipes are planning-only.",
    }


def validate_plan(plan: Plan, evidence: Evidence) -> Plan:
    known_evidence = set(evidence.for_planner()["evidence_ids"])
    if not set(plan.evidence_ids).issubset(known_evidence):
        raise ValueError("Plan references an evidence ID that was not supplied.")
    if plan.action != "propose":
        return plan
    recipe = tuple(step.method for step in plan.steps)
    if recipe not in RECIPES:
        raise ValueError("Unsupported method order. Choose P, Q, L, P -> Q, or L -> Q.")
    layers = {layer.name: layer for layer in evidence.layers}
    for step in plan.steps:
        if len(step.layers) != len(set(step.layers)):
            raise ValueError("A step must not repeat a target layer.")
        for name in step.layers:
            if name not in layers:
                raise ValueError(f"Unknown target layer: {name}.")
            layer = layers[name]
            if layer.kind not in METHODS[step.method].layer_types:
                raise ValueError(f"{step.method} does not support {layer.kind} layer {name}.")
            if step.method == "fairlrf" and step.parameters.rank > min(layer.weight_shape):
                raise ValueError(f"Rank exceeds the matrix dimensions of {name}.")
    return plan
