"""Deterministic Markdown reporting from saved observations and validated plans."""

import json

from .methods import METHODS
from .session import Session


def fraction(value) -> str:
    return "Unavailable" if value is None else f"{value:.6f}"


def render_report(session: Session) -> str:
    state = session.state
    lines = [
        "# FairCompressAgent session report", "",
        "Scope: real baseline evaluation and planning. Compression execution is not implemented.", "",
        "## Current requirements", "",
    ]
    prefs = state.preferences
    lines.extend([
        f"- Maximum P_avg drop: {prefs.max_p_avg_drop * 100:g} percentage points."
        if prefs.max_p_avg_drop is not None else "- Maximum P_avg drop: disabled.",
        f"- Maximum EOpp1: {prefs.max_eopp1:g} (fraction)."
        if prefs.max_eopp1 is not None else "- Maximum EOpp1: disabled.",
        f"- Maximum parameter storage: {prefs.max_parameter_bytes:,} bytes ({prefs.max_parameter_bytes / 2**20:.3f} MiB)."
        if prefs.max_parameter_bytes is not None else "- Maximum parameter storage: disabled.",
        f"- Efficiency goal: {prefs.efficiency_goal or 'unspecified'}.",
        "- Only explicit user requests update numeric bounds; vague feedback leaves them unchanged.", "",
    ])
    if state.baseline_ready:
        evidence = session.evidence()
        metrics, costs = evidence.metrics, evidence.costs
        if state.mode == "demo":
            lines.extend(["Source: bundled archived measured baseline. This session performed no new inference.",
                          state.provenance.get("description", ""), ""])
        lines.extend([
            "## Measured baseline", "",
            f"Dataset: Fitzpatrick-17k; {evidence.num_classes} fixed classes; VGG-11/112.",
            f"Full validation: {evidence.validation_samples:,} samples. Training manifest: {evidence.train_samples:,} samples.",
            "The test split was not used.", "",
            f"Preprocessing: {evidence.preprocessing}. No ImageNet normalization.", "",
            "| Metric | Observed value (fraction) |",
            "| --- | ---: |",
            f"| P_avg | {fraction(metrics['p_avg'])} |",
            f"| EOpp1 | {fraction(metrics['eopp1'])} |",
            f"| Overall accuracy | {fraction(metrics['overall']['accuracy'])} |", "",
            f"EOpp1 coverage: {len(metrics['eopp1_class_ids'])}/{evidence.num_classes} classes with true support in both groups.",
            f"Unknown group: {metrics['unknown_group_samples']} samples, included only in overall metrics.", "",
            "| Population | Samples | Macro precision | Macro recall | Macro F1 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for name, group in [("Overall", metrics["overall"])] + [
            (group["name"], group) for group in metrics["groups"].values()
        ]:
            lines.append(
                f"| {name} | {group['samples']} | {fraction(group['macro_precision'])} | "
                f"{fraction(group['macro_recall'])} | {fraction(group['macro_f1'])} |"
            )
        lines.extend([
            "", "P_avg equally weights the two group macro precisions across the full class list.",
            "Precision zero denominators contribute zero. EOpp1 excludes classes without positives in either group.",
            "Full confusion matrices and class supports are saved in metrics.json.",
            "Per-sample predictions are saved in predictions.csv." if (session.directory / "predictions.csv").exists()
            else "Per-sample predictions are not included in this archived demo summary.", "",
            f"Parameter count: {costs['parameter_count']:,}; nonzero parameters: {costs['nonzero_count']:,}.",
            f"Current parameter tensors: {costs['parameter_bytes']:,} bytes ({costs['parameter_bytes'] / 2**20:.3f} MiB).",
            "These bytes describe the current dense representation; they are not a compressed file size.", "",
            f"Evaluation wall time: {evidence.evaluation['wall_seconds']:.3f} s.",
            f"Inference loop including data loading and transfers: {evidence.evaluation['inference_loop_seconds']:.3f} s.",
            f"Device: {evidence.evaluation['device']}; batch size: {evidence.evaluation['batch_size']}; workers: {evidence.evaluation['workers']}.",
            "Evaluation time is not a deployment latency benchmark.",
            "Hardware latency: unmeasured. Hardware energy: unmeasured.", "",
            "Parameter-bearing layers (the complete module structure is in profile.json):", "",
            "| Layer | Type | Weight shape | Parameters | Nonzeros | Bytes |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ])
        for layer in evidence.layers:
            shape = " x ".join(map(str, layer.weight_shape))
            lines.append(
                f"| {layer.name} | {layer.kind} | {shape} | {layer.parameter_count:,} | "
                f"{layer.nonzero_count:,} | {layer.parameter_bytes:,} |"
            )
        lines.append("")
    else:
        lines.extend(["## Baseline", "", "No completed evaluation is saved.", ""])
    lines.extend(["## Current plan", ""])
    current = session.current_plan
    if current is None:
        lines.append("No active validated plan for the current requirements and feedback.")
    else:
        plan = current.plan
        lines.extend([
            f"Action: {plan.action}; parent candidate: {plan.parent_candidate_id}.",
            f"Source API call: calls/{current.call_id:04d}.json.",
            "This is a proposal, not an executed or measured compression result.", "",
            "Planner explanation:", "",
        ])
        lines.extend("> " + line for line in plan.rationale.splitlines())
        lines.append("")
        for index, step in enumerate(plan.steps, 1):
            lines.extend([
                f"{index}. {METHODS[step.method].title}: {', '.join(step.layers)}.",
                "   Parameters: " + json.dumps(step.parameters.model_dump(), ensure_ascii=False) + ".",
            ])
        if plan.steps:
            lines.extend(["", "Execution prerequisites from the method catalogue:", ""])
            requirements = dict.fromkeys(
                item for step in plan.steps for item in METHODS[step.method].requirements
            )
            lines.extend("- " + item for item in requirements)
        seconds = plan.suggested_budget.accelerator_seconds
        lines.extend([
            "", f"Suggested accelerator budget: {seconds:g} s." if seconds is not None else "Suggested accelerator budget: unspecified.",
            plan.suggested_budget.rationale, "",
            "Evidence references: " + ", ".join(plan.evidence_ids) + ".", "",
        ])
        if plan.required_evidence:
            lines.extend(["Additional evidence requested by the planner:", ""])
            lines.extend("- " + item for item in plan.required_evidence)
            lines.append("")
    lines.extend(["", "## Execution previews", "",
                  "Previews do not produce compressed models or measured candidate metrics.", ""])
    if not state.previews:
        lines.append("No execution previews have been saved.")
    for preview in state.previews:
        lines.extend(["", f"### {preview.id}", "", f"Parent: {preview.parent_candidate_id}. Status: execution preview.", "",
                      "Agent explanation:", ""])
        lines.extend("> " + line for line in preview.rationale.splitlines())
        lines.extend(["", "| Order | Method | Logical target layers | Parameters |",
                      "| --- | --- | --- | --- |"])
        for index, step in enumerate(preview.steps, 1):
            lines.append(f"| {index} | {METHODS[step.method].title} | {', '.join(step.layers)} | {json.dumps(step.parameters.model_dump())} |")
        seconds = preview.suggested_budget.accelerator_seconds
        lines.extend(["", f"Suggested budget: {seconds:g} accelerator seconds." if seconds is not None else "Suggested budget: unspecified.",
                      preview.suggested_budget.rationale, "",
                      "Requirements at proposal time: " + json.dumps(preview.preferences.model_dump()) + ".", ""])
        if preview.preferences != state.preferences:
            lines.extend(["Requirements have changed since this preview. Reconsider it under the current bounds.", ""])
        if preview.estimates:
            lines.extend(["Theoretical structure cost only:", "", "```json", json.dumps(preview.estimates, indent=2), "```", ""])
        lines.extend(["Prerequisites and missing evidence:", ""])
        lines.extend("- " + item for item in dict.fromkeys([*preview.prerequisites, *preview.required_evidence]))
        lines.extend(["", "Candidate P_avg, EOpp1, latency and energy: unmeasured."])
    if state.feedback:
        lines.extend(["", "## User feedback", ""])
        for item in state.feedback:
            lines.extend("> " + line for line in item.splitlines())
            lines.append("")
    lines.extend([
        "", "## Pending work", "",
        "- Implement and validate compression operators and recovery training.",
        "- Collect candidate measurements before assessing any three-way trade-off.",
        "- Measure deployment latency and energy with the hardware collaborators.",
    ])
    if state.api is None:
        lines.append("- Configure an API endpoint and model to enable planning; no API calls have been requested by this report.")
    else:
        lines.append("- Endpoint: " + state.api.base_url + "; model: " + state.api.model + ".")
    lines.extend([
        "", f"Saved valid plans: {len(state.plans)}. All prior plan snapshots remain in session.json.",
        "API call records, when present, are in calls/. A report export does not invoke an LLM.", "",
        "Agent turns are in turns/; typed tool arguments and results are in tools/; user notes are in work/.", "",
    ])
    return session.redact("\n".join(lines))


def export_report(session: Session):
    path = session.directory / "report.md"
    path.write_text(render_report(session), encoding="utf-8")
    return path
