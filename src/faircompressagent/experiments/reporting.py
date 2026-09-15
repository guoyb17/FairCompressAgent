"""Tables and scientific plots from measured artifacts, without LLM rewriting."""

from collections import defaultdict
from pathlib import Path
import csv
import json
import math
import statistics
import shutil
import xml.etree.ElementTree as ET

import numpy as np

from .protocol import BASELINE_P, BASELINE_D, BASELINE_BYTES, assessment, choose, requirements
from .store import read_json


COLORS = {"random": "#64748b", "tpe": "#d97706", "oneshot": "#7c3aed", "agent": "#0284c7"}


def csv_file(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def api_stats(path):
    calls = [read_json(p) for p in (path / "calls").glob("*.json")]
    return {"api_requests": len(calls), "api_errors": sum(r["status"] != "completed" for r in calls),
            "completion_limit_hits": sum(any(c.get("finish_reason") == "length" for c in r.get("response", {}).get("choices", [])) for r in calls),
            "input_tokens": sum((r.get("response", {}).get("usage") or {}).get("prompt_tokens", 0) or 0 for r in calls),
            "output_tokens": sum((r.get("response", {}).get("usage") or {}).get("completion_tokens", 0) or 0 for r in calls),
            "api_seconds": sum(r.get("seconds", 0) for r in calls),
            "actual_models": ";".join(sorted({r["response"]["model"] for r in calls if "response" in r}))}


def session_row(state, path):
    selected = state["selection"]
    candidate_id = selected.get("candidate_id") or selected.get("least_violating_id")
    record = next((r for r in state["observations"] if r["candidate_id"] == candidate_id), None)
    row = {"profile": state["profile"], "controller": state["controller"], "search_seed": state["seed"],
           "session_status": state["status"], "selection_status": selected["status"], "candidate_id": candidate_id,
           "feasible": selected["status"] == "feasible", "distinct_evaluations": len(state["observations"]),
           "completed_with_feasible_selection": state["status"] == "completed" and selected["status"] == "feasible",
           "session_error": state.get("error", ""),
           "charged_model_minutes": state["charged_model_seconds"] / 60,
           "controller_wall_seconds": state.get("ended_unix", state["started_unix"]) - state["started_unix"], **api_stats(path)}
    if record and record["status"] == "completed":
        row.update(p_avg=record["metrics"]["p_avg"], eopp1=record["metrics"]["eopp1"],
                   storage_bytes=record["cost"]["inference_bytes"], storage_ratio=record["cost"]["inference_bytes"] / BASELINE_BYTES,
                   violation=assessment(record["metrics"], record["cost"], state["bounds"])["violation"])
    return row


def plots(destination, candidates, states):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.0, 4.3), layout="constrained")
    method_colors = {"P": "#64748b", "Q": "#d97706", "L": "#0284c7", "PQ": "#dc2626", "LQ": "#7c3aed"}
    for method, color in method_colors.items():
        rows = [r for r in candidates if r["recipe"]["method"] == method]
        ax.scatter([r["metrics"]["p_avg"] * 100 for r in rows], [r["metrics"]["eopp1"] for r in rows],
            s=[35 + 100 * (1-r["cost"]["inference_bytes"]/BASELINE_BYTES) for r in rows],
            c=color, label=method, alpha=0.8, edgecolors="white", linewidths=0.5)
    ax.scatter([BASELINE_P*100], [BASELINE_D], marker="*", color="black", s=120, label="Baseline", zorder=5)
    ax.axhline(0.2, color="#94a3b8", linestyle="--", linewidth=1)
    ax.axvline((BASELINE_P-0.03)*100, color="#94a3b8", linestyle="--", linewidth=1)
    ax.set(xlabel="Measured validation P_avg (%) — higher is better", ylabel="Measured validation EOpp1 — lower is better",
           title="Real candidate bank (seed 4242)")
    fig.text(0.5, -0.025, "Larger markers indicate lower actual tensor storage; dashed lines show F utility/fairness bounds.", ha="center", fontsize=8)
    ax.grid(alpha=0.15)
    ax.legend(ncols=3, loc="best")
    fig.savefig(destination / "candidate-bank.png", dpi=200, bbox_inches="tight")
    fig.savefig(destination / "candidate-bank.pdf", bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.0), layout="constrained")
    for column, profile in enumerate(("U", "F")):
        relevant = [s for s in states if s["profile"] == profile]
        max_minutes = max([s["charged_model_seconds"]/60 for s in relevant] or [1])
        xgrid = np.linspace(0, max_minutes, 200)
        for controller, color in COLORS.items():
            grouped = [s for s in relevant if s["controller"] == controller]
            stacks = [[], []]
            for state in grouped:
                times, storage, violation = [0.], [np.nan], [np.nan]
                observations = []
                for record in state["observations"]:
                    observations.append(record)
                    selected = choose(observations, state["bounds"])
                    chosen_id = selected.get("candidate_id")
                    chosen = next((r for r in observations if r["candidate_id"] == chosen_id), None)
                    times.append(record["cumulative_model_seconds"]/60)
                    storage.append(chosen["cost"]["inference_bytes"]/BASELINE_BYTES if chosen else np.nan)
                    violation.append(selected.get("violation", np.nan))
                indices = np.searchsorted(times, xgrid, side="right") - 1
                for row, values in enumerate((storage, violation)):
                    y = np.array(values)[indices]
                    stacks[row].append(y)
                    axes[row, column].step(times, values, where="post", color=color, alpha=0.18, linewidth=1)
                    if state["status"] != "completed" and np.isfinite(values[-1]):
                        axes[row, column].scatter([times[-1]], [values[-1]], marker="x", color=color, s=25, zorder=5)
            for row in (0, 1):
                if stacks[row]:
                    matrix = np.array(stacks[row])
                    valid = np.any(np.isfinite(matrix), axis=0)
                    median = np.full(xgrid.shape, np.nan)
                    if valid.any():
                        median[valid] = np.nanmedian(matrix[:, valid], axis=0)
                    axes[row, column].plot(xgrid, median, color=color, label=controller, linewidth=1.8)
        axes[0, column].set(title=f"{profile}: best feasible observed storage", ylabel="Actual storage / baseline")
        axes[1, column].set(title=f"{profile}: constraint violation", ylabel="Minimum normalized violation", xlabel="Charged model time in replay (minutes)")
        oracle = choose(candidates, requirements(profile))
        if oracle.get("candidate_id"):
            optimum = next(r for r in candidates if r["candidate_id"] == oracle["candidate_id"])
            axes[0, column].axhline(optimum["cost"]["inference_bytes"] / BASELINE_BYTES, color="black", linestyle="--", linewidth=0.9, label="Finite-bank reference")
        if "violation" in oracle:
            axes[1, column].axhline(oracle["violation"], color="black", linestyle="--", linewidth=0.9)
        if relevant and not any(choose(s["observations"], s["bounds"]).get("candidate_id") for s in relevant):
            axes[0, column].text(0.5, 0.5, "No feasible observed candidate", transform=axes[0, column].transAxes, ha="center", color="#64748b")
            axes[0, column].set_ylim(0, 1.05)
        for row in (0, 1):
            axes[row, column].grid(alpha=0.15)
            axes[row, column].set_xlim(0, max_minutes)
        if relevant:
            axes[0, column].legend(ncols=2, fontsize=8)
    fig.suptitle("Measured-bank replay — thin: seeds; thick: available-observation median; ×: failed session", fontsize=10)
    fig.savefig(destination / "replay-budget.png", dpi=200)
    fig.savefig(destination / "replay-budget.pdf")
    plt.close(fig)


def report(config, store):
    destination = Path(__file__).resolve().parents[3] / "docs" / "results" / store.root.name
    destination.mkdir(parents=True, exist_ok=True)
    if (store.root / "protocol.json").exists():
        public_protocol = store.load("protocol.json")
        public_protocol["config"] = {k: v for k, v in public_protocol["config"].items()
            if k not in {"dataset_dir", "checkpoint", "output_dir", "env_file"}}
        public_protocol["dataset"] = "Fitzpatrick-17k, 114 classes, fixed author-provided manifests"
        public_protocol["checkpoint_name"] = config.checkpoint.name
        if (store.root / "frozen.json").exists():
            public_protocol["grid_freeze"] = store.load("frozen.json")
        if (store.root / "controller-frozen.json").exists():
            public_protocol["controller_freeze"] = store.load("controller-frozen.json")
        if (store.root / "environment.json").exists():
            public_protocol["environment"] = {k: v for k, v in store.load("environment.json").items() if k != "executable"}
        if (store.root / "source-snapshot.json").exists():
            public_protocol["implementation_archive"] = store.load("source-snapshot.json")
            shutil.copyfile(store.root / "source-snapshot.zip", destination / "source-snapshot.zip")
        (destination / "protocol.json").write_text(json.dumps(public_protocol, indent=2) + "\n", encoding="utf-8")
    if (store.root / "environment-packages.json").exists():
        (destination / "environment-packages.json").write_text(json.dumps(store.load("environment-packages.json"), indent=2) + "\n", encoding="utf-8")
    verification = {"scope": "Recorded checks; unavailable records are not counted as passes.",
                    "other_operating_system_ci": "Configured, not executed on this Windows host."}
    for name in ("bank", "final-audit"):
        path = store.root / "verification" / f"{name}.json"
        if path.exists():
            verification[name] = read_json(path)
    verification["regressions"] = []
    for path in sorted((store.root / "verification").glob("pytest-*.xml")):
        suite = ET.parse(path).getroot().find("testsuite")
        counts = {key: int(suite.attrib.get(key, 0)) for key in ("tests", "failures", "errors", "skipped")}
        verification["regressions"].append({"record": path.name, **counts,
            "passed": counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"],
            "seconds": float(suite.attrib["time"])})
    (destination / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    candidates = [read_json(p) for p in sorted((store.root / "bank-index").glob("*.json"))]
    complete = [r for r in candidates if r["status"] == "completed"]
    oracle = {profile: choose(complete, requirements(profile)) for profile in ("U", "F")}
    (destination / "finite-bank-reference.json").write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
    paths = sorted((store.root / "search").glob("*/result.json"))
    states = [read_json(p) for p in paths]
    rows = [session_row(s, p.parent) for s, p in zip(states, paths, strict=True)]
    csv_file(destination / "controller-sessions.csv", rows)
    trace_rows = []
    for state in states:
        for index, record in enumerate(state["observations"], start=1):
            selected = choose(state["observations"][:index], state["bounds"])
            trace_rows.append({"profile": state["profile"], "controller": state["controller"], "search_seed": state["seed"],
                "query": index, "candidate_id": record["candidate_id"], "candidate_status": record["status"],
                "session_status": state["status"], "charged_cumulative_minutes": record["cumulative_model_seconds"]/60,
                **record.get("metrics", {}), "inference_bytes": record.get("cost", {}).get("inference_bytes"),
                "best_feasible_observed_id": selected.get("candidate_id"),
                "least_violating_observed_id": selected.get("least_violating_id"),
                "minimum_normalized_violation": selected.get("violation")})
    csv_file(destination / "search-traces.csv", trace_rows)
    candidate_rows = [{"candidate_id": r["candidate_id"], "status": r["status"], **r.get("metrics", {}),
        **{k: r.get("cost", {}).get(k) for k in ("inference_bytes", "parameter_count", "nonzero_count", "quantized_count", "quantized_parameter_fraction")},
        "model_seconds": r.get("model_seconds"), "seed": r.get("seed"),
        **{k: r.get("recipe", {}).get(k) for k in ("method", "layers", "strength", "beta")}} for r in candidates]
    csv_file(destination / "candidate-bank.csv", candidate_rows)
    timing_rows = []
    for r in candidates:
        for step in r.get("steps", []):
            timing_rows.append({"candidate_id": r["candidate_id"], "step": step["index"], "operator": step["operator"],
                                **{f"{k}_seconds": v for k, v in step.get("timing", {}).items()},
                                "recovery_epochs": len(step.get("recovery_losses", []))})
    csv_file(destination / "operator-times.csv", timing_rows)
    aggregates = []
    for profile in ("U", "F"):
        for controller in COLORS:
            group = [r for r in rows if r["profile"] == profile and r["controller"] == controller]
            feasible = [r for r in group if r["completed_with_feasible_selection"]]
            aggregates.append({"profile": profile, "controller": controller, "sessions": len(group),
                "completed_sessions": sum(r["session_status"] == "completed" for r in group),
                "feasible_observed_sessions": sum(r["feasible"] for r in group), "feasible_sessions": len(feasible),
                "median_feasible_storage_ratio": statistics.median([r["storage_ratio"] for r in feasible]) if feasible else None,
                "median_feasible_p_avg": statistics.median([r["p_avg"] for r in feasible]) if feasible else None,
                "median_feasible_eopp1": statistics.median([r["eopp1"] for r in feasible]) if feasible else None,
                "median_violation": statistics.median([r["violation"] for r in group if "violation" in r]) if any("violation" in r for r in group) else None,
                "mean_queries": statistics.mean([r["distinct_evaluations"] for r in group]) if group else None,
                "median_replay_minutes": statistics.median([r["charged_model_minutes"] for r in group]) if group else None,
                "api_requests": sum(r["api_requests"] for r in group),
                "completion_limit_hits": sum(r["completion_limit_hits"] for r in group)})
    csv_file(destination / "main-results.csv", aggregates)
    def display(value, digits=3):
        return "--" if value is None else f"{value:.{digits}f}"
    tex = ["% Generated from actual measured artifacts; no test-based candidate selection.",
           "\\begin{tabular}{llrrrrrrr}", "\\toprule", "Request & Controller & Completed & Feasible & Storage & $P_{avg}$ & EOpp1 & Viol. & Queries \\\\", "\\midrule"]
    for a in aggregates:
        tex.append(f"{a['profile']} & {a['controller']} & {a['completed_sessions']}/{a['sessions']} & {a['feasible_sessions']}/{a['sessions']} & {display(a['median_feasible_storage_ratio'])} & {display(a['median_feasible_p_avg'])} & {display(a['median_feasible_eopp1'])} & {display(a['median_violation'])} & {display(a['mean_queries'],1)} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "% Feasible requires a completed controller session. Failed sessions may still retain feasible initialization observations.",
            "% Storage is the median actual tensor-byte ratio among completed feasible selections; -- means none.",
            "% Viol. is the median best-observed normalized violation across all sessions, including initialization fallback after failure."]
    (destination / "main-results.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    setup_tex = r"""% Editable manuscript fragment; every sentence occupies one source line.
We evaluate FairCompressAgent on Fitzpatrick-17k using a VGG-11 variant with 114 output classes and $112\times112$ RGB inputs.
The fixed split contains 9,917 training images and 3,306 validation images; the test partition is evaluated only after the final recipes are frozen.
We use $P_{\mathrm{avg}}$, the unweighted mean of the two groups' macro precision over all 114 classes, as the primary utility metric.
Fitzpatrick types 1--3 and 4--6 define the Light and Dark groups, respectively.
EOpp1 is the mean absolute group TPR difference over classes with positive support in both groups, with coverage reported explicitly.
Unknown skin types contribute to overall accuracy but are excluded from grouped metrics.

The candidate bank crosses five recipes (P, Q, L, P$\rightarrow$Q, and L$\rightarrow$Q), two target-layer sets, two compression strengths, and $\beta\in\{5/9,1\}$.
Scoring uses exact diagonal Hessians on 256 fixed, class-covering training samples per group, with sample-weighted aggregation of minibatch means.
Every complete recipe receives two recovery epochs with SGD, learning rate 0.001, momentum 0.9, and batch size 64.
This is a uniform short-budget adaptation of the methods, rather than a reproduction of their original recovery schedules.
Efficiency is measured as the tensor bytes of the executable dense FP32 representation; pruning masks and power-of-two values are not credited with unimplemented packed storage savings.

Random search, constrained finite-catalogue multivariate TPE, a one-shot LLM order, and the adaptive Agent query the same real candidate bank under search seeds 11, 22, and 33.
Each session starts with the same three measured P/Q/L candidates, charged against its limits of 12 distinct candidates and 120 model minutes.
Unqueried metrics and durations are hidden, while each trajectory pays the measured cost of every queried recipe despite physical cache reuse.
The LLM comparison uses the locally configured endpoint and model; request records contain the effective transport settings, and tool calls run serially.
We report controller completion separately from the existence of a feasible observed candidate, retaining every failed session.
Additional scoring and recovery seeds 4243 and 4244 are applied to the fixed search-seed-11 finalists, with identical recipes deduplicated.
Two separate online cases execute fresh models and verify explicit numeric feedback, note writing and reading, and report export.
"""
    (destination / "experimental-setup.tex").write_text(setup_tex, encoding="utf-8")
    repetitions = []
    for path in sorted((store.root / "replication").glob("seed-*/*/result.json")):
        r = read_json(path)
        repetitions.append({"candidate_id": r["candidate_id"], "seed": r["seed"], "status": r["status"], **r.get("metrics", {}), "model_seconds": r.get("model_seconds")})
    csv_file(destination / "replications.csv", repetitions)
    finalist_path = store.root / "replication/frozen-finalists.json"
    finalists = read_json(finalist_path)["finalists"] if finalist_path.exists() else {}
    seed_rows = []
    for candidate_id in sorted(finalists):
        base = next((r for r in complete if r["candidate_id"] == candidate_id), None)
        records = ([{"seed": config.bank_seed, **base["metrics"]}] if base else [])
        records += [r for r in repetitions if r["candidate_id"] == candidate_id and r["status"] == "completed"]
        if not records:
            continue
        p_values, d_values = [r["p_avg"] for r in records], [r["eopp1"] for r in records]
        roles = []
        for role in finalists[candidate_id]:
            source = next((s for s in states if s["controller"] == role["controller"] and s["profile"] == role["profile"] and s["seed"] == role["search_seed"]), None)
            roles.append({**role, "original_controller_session_status": source["status"] if source else "unavailable"})
        row = {"candidate_id": candidate_id, "training_scoring_seeds": ";".join(str(r["seed"]) for r in records),
               "n": len(records), "p_avg_mean": statistics.mean(p_values),
               "p_avg_sd": statistics.stdev(p_values) if len(records) > 1 else None,
               "eopp1_mean": statistics.mean(d_values), "eopp1_sd": statistics.stdev(d_values) if len(records) > 1 else None,
               "original_roles": json.dumps(roles)}
        for profile in ("U", "F"):
            row[f"{profile}_feasible_runs"] = sum(assessment(r, base["cost"], requirements(profile))["feasible"] for r in records) if base else None
            row[f"{profile}_additional_seed_feasible_runs"] = sum(assessment(r, base["cost"], requirements(profile))["feasible"] for r in records if r["seed"] != config.bank_seed) if base else None
        row["additional_seed_count"] = sum(r["seed"] != config.bank_seed for r in records)
        seed_rows.append(row)
    csv_file(destination / "training-seed-summary.csv", seed_rows)
    if seed_rows:
        seed_tex = ["% Seed 4242 plus the predeclared additional training/scoring seeds; sample standard deviations.",
                    "\\begin{tabular}{lrrrrr}", "\\toprule", "Candidate & $n$ & $P_{avg}$ & EOpp1 & U new & F new \\\\", "\\midrule"]
        for r in seed_rows:
            seed_tex.append(f"{r['candidate_id']} & {r['n']} & ${display(r['p_avg_mean'],4)} \\pm {display(r['p_avg_sd'],4)}$ & ${display(r['eopp1_mean'],4)} \\pm {display(r['eopp1_sd'],4)}$ & {r['U_additional_seed_feasible_runs']}/{r['additional_seed_count']} & {r['F_additional_seed_feasible_runs']}/{r['additional_seed_count']} \\\\")
        seed_tex += ["\\bottomrule", "\\end{tabular}", "% Means include the selection seed 4242; U/F new count feasibility on 4243 and 4244 only."]
        (destination / "training-seeds.tex").write_text("\n".join(seed_tex) + "\n", encoding="utf-8")
    test_rows = []
    test_base_path = store.root / "test/baseline/test.json"
    test_base = read_json(test_base_path)["metrics"]["p_avg"] if test_base_path.exists() else None
    for path in sorted((store.root / "test").glob("*/test.json")):
        r = read_json(path)
        test_rows.append({"model": path.parent.name, "samples": r["samples"], "p_avg": r["metrics"]["p_avg"],
            "eopp1": r["metrics"]["eopp1"], "overall_accuracy": r["metrics"]["overall"]["accuracy"],
            "eopp1_coverage": len(r["metrics"]["eopp1_class_ids"]), "inference_bytes": r["cost"]["inference_bytes"],
            "p_avg_drop_from_test_baseline": test_base-r["metrics"]["p_avg"] if test_base is not None else None})
    csv_file(destination / "test-results.csv", test_rows)
    test_groups = defaultdict(list)
    for row in test_rows:
        test_groups["baseline" if row["model"] == "baseline" else row["model"].rsplit("-", 1)[0]].append(row)
    test_summary = []
    for candidate_id in sorted(test_groups, key=lambda key: (key != "baseline", key)):
        group = test_groups[candidate_id]
        summary_row = {"candidate_id": candidate_id, "n": len(group), "samples": group[0]["samples"],
                       "storage_ratio": group[0]["inference_bytes"]/BASELINE_BYTES}
        for metric in ("p_avg", "eopp1", "overall_accuracy"):
            values = [r[metric] for r in group]
            summary_row[f"{metric}_mean"] = statistics.mean(values)
            summary_row[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else None
        test_summary.append(summary_row)
    csv_file(destination / "test-summary.csv", test_summary)
    if test_summary:
        test_tex = ["% Fixed search-seed-11 recipes evaluated on test; no test-based selection.",
                    "\\begin{tabular}{lrrrr}", "\\toprule", "Candidate & $n$ & Storage & $P_{avg}$ & EOpp1 \\\\", "\\midrule"]
        for row in test_summary:
            values = [f"${display(row[metric+'_mean'],4)}" + (f" \\pm {display(row[metric+'_sd'],4)}" if row[metric+'_sd'] is not None else "") + "$" for metric in ("p_avg", "eopp1")]
            test_tex.append(f"{row['candidate_id']} & {row['n']} & {display(row['storage_ratio'])} & {values[0]} & {values[1]} \\\\")
        test_tex += ["\\bottomrule", "\\end{tabular}"]
        (destination / "test-results.tex").write_text("\n".join(test_tex) + "\n", encoding="utf-8")
    online_paths = sorted((store.root / "online").glob("*/result.json"))
    online_rows = []
    online_text = ["# Real online system cases", "",
                   "These cases execute fresh models; candidate-bank lookup does not replace their model work.",
                   "A numeric preference update triggers reselection, but need not change the selected ID when the updated constraint is nonbinding or all observed candidates remain infeasible.", ""]
    for path in online_paths:
        state = read_json(path)
        row = session_row(state, path.parent)
        before = choose(state["observations"][:3], requirements(state["profile"]))
        after = choose(state["observations"][:3], state["bounds"])
        get_id = lambda result: result.get("candidate_id") or result.get("least_violating_id")
        row.update(initial_selection_id=get_id(before), selection_after_feedback_on_same_observations=get_id(after),
                   feedback_alone_changed_initial_selection=get_id(before) != get_id(after))
        online_rows.append(row)
        tool_records = [read_json(p) for p in sorted((path.parent / "tools").glob("*.json"))]
        sequence = [r["tool"] for r in tool_records if r["status"] == "completed"]
        updates = [e["user_quote"] for e in state["events"] if e["kind"] == "requirements_updated"]
        online_text += [f"## {state['profile']}", "", f"Session status: {state['status']}; actual model executions: {len(state['observations'])}; API requests: {row['api_requests']}.",
            "Explicit feedback: " + (" ".join(updates) if updates else "No completed update recorded."),
            f"Initial selection: {get_id(before)}; reselection on the same three observations after feedback: {get_id(after)}; final selection after subsequent executions: {row['candidate_id']}.",
            f"Final selection status: {state['selection']['status']}.",
            "Completed tool sequence: " + " → ".join(sequence) + ".", "",
            "| Candidate | P_avg | EOpp1 | Actual tensor bytes | Feasible under final bounds |",
            "|---|---:|---:|---:|---:|"]
        for record in state["observations"]:
            if record["status"] == "completed":
                online_text.append(f"| {record['candidate_id']} | {record['metrics']['p_avg']:.6f} | {record['metrics']['eopp1']:.6f} | {record['cost']['inference_bytes']} | {assessment(record['metrics'], record['cost'], state['bounds'])['feasible']} |")
        online_text += ["", "The session's original note, raw calls, tool outputs, predictions, and model files remain in the ignored run directory.", ""]
    csv_file(destination / "online-cases.csv", online_rows)
    (destination / "online-cases.md").write_text("\n".join(online_text), encoding="utf-8")
    plots(destination, complete, states)
    summary = {"measured_candidates": len(complete), "indexed_candidates": len(candidates), "controller_sessions": len(states),
        "completed_controller_sessions": sum(s["status"] == "completed" for s in states),
        "replications_completed": sum(r["status"] == "completed" for r in repetitions),
        "online_sessions_completed": sum(r["session_status"] == "completed" for r in online_rows),
        "test_evaluations": len(test_rows), "conservative_model_hours": store.used_seconds()/3600,
        "model_hours_limit": config.model_budget_seconds/3600,
        "failed_model_jobs": sum(r["status"] in {"failed", "interrupted"} for r in store.ledger()), "api_calls": sum(r["api_requests"] for r in rows + online_rows)}
    expected = store.load("frozen.json").get("candidate_count", 0) if (store.root / "frozen.json").exists() else 0
    summary["expected_candidates"] = expected
    summary["controller_api_calls"] = summary.pop("api_calls")
    summary["total_api_calls_including_preflight"] = len(list(store.root.rglob("calls/*.json")))
    summary["failed_controller_sessions"] = sum(s["status"] == "failed" for s in states)
    summary["controller_completion_limit_hits"] = sum(r["completion_limit_hits"] for r in rows)
    summary["expected_replications"] = len(finalists) * len(config.replication_seeds)
    summary["expected_test_evaluations"] = 1 + len(finalists) * (1 + len(config.replication_seeds))
    finished = (expected > 0 and len(complete) == expected and len(states) == 24
                and all(s["status"] in {"completed", "failed"} for s in states)
                and summary["online_sessions_completed"] == 2 and bool(finalists)
                and summary["replications_completed"] == summary["expected_replications"]
                and len(test_rows) == summary["expected_test_evaluations"])
    summary["execution_status"] = ("finished_with_controller_failures" if summary["failed_controller_sessions"] else "complete") if finished else "in_progress_or_partial"
    store.save("summary.json", summary)
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["# FairCompressAgent: measured experimental results", "", f"Execution status: {summary['execution_status']}.", "",
        f"The execution produced {len(complete)} completed candidates, {len(states)} controller sessions, {summary['replications_completed']} additional training-seed runs, {summary['online_sessions_completed']} completed online cases, and {summary['test_evaluations']} test evaluations.",
        f"Conservative model-job wall time was {summary['conservative_model_hours']:.3f} hours against a 24-hour budget; it includes CPU preparation/SVD, evaluation, failed attempts and checkpoint I/O.", "",
        "## Protocol", "",
        "All candidates use Fitzpatrick-17k, the fixed 9,917-image training manifest, all 3,306 validation images, and VGG-11 with 112-pixel input and 114 classes.",
        "P_avg averages the two groups' macro precision on all 114 classes; EOpp1 averages absolute TPR differences over classes with positive support in both groups.",
        "Unknown skin types contribute to overall metrics only.",
        "Hessian scores use 256 stratified training images per group and exact signed diagonal Hessians, with sample-weighted batch aggregation.",
        "Each complete recipe receives two FP32 recovery epochs; this is a uniform short-budget adaptation, not a reproduction of each source paper's original training schedule.",
        "The accepted baseline enables cuDNN TF32 convolutions; this setting is preserved. Matrix multiplications use IEEE FP32, with no AMP.",
        "Storage reports actual dense inference tensor bytes. Power-of-two values are not counted as low-bit packed tensors, and sparse dense tensors are not counted as sparse encodings.", "",
        "## Controller comparison", "",
        "The four controllers search the same measured candidate bank under three search seeds and two requests.",
        "The initial P/Q/L candidates count against every session's 12-candidate and 120-minute model-cost limits.",
        "Unqueried measurements and durations are absent from controller context. Cross-session caching saves execution time but does not remove per-trajectory charges.",
        f"The API endpoint and model are supplied by local configuration. Requests use temperature {config.llm.temperature}, the session seed, and a completion allowance of {config.llm.max_completion_tokens} tokens.",
        "The pinned smolagents 1.26 loop requests native function calls but serializes past calls and results into assistant/user text observations. Raw response reasoning is logged, while the SDK does not replay that private reasoning in its observation memory.",
        "Hosted inference is not claimed to be fully deterministic.", "",
        "| Request | Controller | Completed sessions | Completed and feasible | Median feasible storage ratio | Median feasible P_avg | Median feasible EOpp1 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for a in aggregates:
        lines.append(f"| {a['profile']} | {a['controller']} | {a['completed_sessions']}/{a['sessions']} | {a['feasible_sessions']}/{a['sessions']} | {display(a['median_feasible_storage_ratio'])} | {display(a['median_feasible_p_avg'])} | {display(a['median_feasible_eopp1'])} |")
    lines += ["", "Storage/metric medians in this table include completed controller sessions with feasible selections only; failed requests remain explicitly counted in the denominator.",
              "A failed planner may retain a feasible common-initialization candidate. That observation remains in its trace and CSV, but is not counted as successful planning.",
              "The complete per-session CSV also records the least-violating candidate for infeasible searches and all request failures.",
              f"{summary['failed_controller_sessions']} controller sessions failed; the API returned finish_reason=length on {summary['controller_completion_limit_hits']} controller requests.",
              "The frozen request settings and prompts were not changed after formal search began, and failed sessions were not restarted or replaced.",
              "The original one-shot prompt reused Agent instructions naming unavailable interactive tools. This instruction mismatch confounds interpretation of its failures, which cannot establish a benefit from adaptive search.",
              "A separate, unevaluated-order diagnosis with dedicated one-shot instructions still exhausted the same 8,192-token cap. This compatibility check is not a replacement six-session baseline.",
              "Replay curves retain the best observation available when a session stops, including initialization observations after planner failure; crosses mark failed endpoints.",
              "Thick curves are pointwise medians over available finite observations, with feasible-only storage and all-observation violation; they carry the last observation forward without charging extra evaluations.",
              "Curves alone must therefore not be interpreted as planner completion rates; use the accompanying completion table.", "",
              "## Interpretation and limits", "",
              "The comparison measures finite-space controller decisions, not superiority over all compression methods or all agent frameworks.",
              "All three domain methods share the same evaluator and short recovery protocol; there is no fairness-unaware compression control in this approved matrix, so the experiment does not isolate the causal contribution of fairness scoring itself.",
              "The initial baseline receives no additional recovery epochs. Any utility gain over that baseline cannot be attributed uniquely to compression without a fine-tuning-only control.",
              "LLM explanations comparing sibling recipes are quoted interpretations, not controlled causal ablations of an individual operator.",
              "The F request's storage cap excludes dense P, Q and P→Q by construction. Controller gains under F may therefore reflect use of known representation costs; the failed and prompt-confounded one-shot baseline does not isolate that effect from adaptation to later measured feedback.",
              "Only three controller seeds are available. Search-seed variability and training-seed variability are reported separately and do not support broad significance claims.",
              "Seed 4242 was used to select recipes; three-training-seed means that include it are descriptive and potentially optimistic. Separate feasibility counts for new seeds 4243/4244 are therefore provided.",
              "Each distinct seed-11 recipe was fixed before its additional scoring/recovery runs, including explicitly labeled failed-planner fallbacks or infeasible least-violating selections; identical recipes are executed once per training seed.",
              "Independent replications for terminal endpoints overlapped API-only replay, and the complete set of endpoint roles was consolidated before test evaluation. Replication results were not exposed to controllers.",
              "The author confirmed that the initial checkpoint used only training data and no test-based model selection. The experiment additionally checks manifest ID disjointness; the historical pretraining procedure is not rerun.",
              "No FPGA execution, measured hardware latency, energy result, or second dataset/backbone is claimed.",
              "Budget curves show charged model time in replay. The two online cases are systems checks rather than a wall-time controller benchmark.", "",
              "The observed replay costs remain below the 120-minute ceiling, so this run does not demonstrate controller behavior under a binding model-time limit.",
              "Online reselection is checked on unchanged observations immediately after feedback; later candidate changes are not attributed solely to that feedback when new measurements were also acquired.", "",
              "## Verification and source preservation", "",
              "The accompanying verification.json separates the independent candidate-bank audit, final artifact audit, and recorded software regressions; unexecuted Linux/macOS CI is not counted as a pass.",
              "The source-snapshot.zip archive preserves the exact measured implementation and its hashes in protocol.json. Current version 0.3.1 contains later one-shot instruction, feedback-quote, and finished-session resume repairs; the original results were not rerun or relabeled after those repairs.",
              "A separate low-reasoning sensitivity comparison was proposed but has not been executed; compatibility diagnoses are not included as formal controller outcomes.", "",
              "## Artifacts", "",
              "- `protocol.json`, `environment-packages.json`, and `source-snapshot.zip`: frozen settings, original execution dependencies, and exact measured package source.",
              "- `verification.json`: artifact audits and separate pre-repair/post-repair regression counts.",
              "- `candidate-bank.csv`: every indexed candidate, including failures.",
              "- `operator-times.csv`: measured SVD, scoring, selection and recovery times by recipe step.",
              "- `controller-sessions.csv`: every controller/search seed and API usage.",
              "- `search-traces.csv`: ordered observations and independently accumulated replay charges.",
              "- `main-results.tex`: editable LaTeX table (requires booktabs).",
              "- `experimental-setup.tex`: editable protocol prose with one sentence per source line.",
              "- `replications.csv`, `test-results.csv`, `online-cases.csv`: additional validation when present.",
              "- `test-summary.csv` and `test-results.tex`: held-out test means and training-seed standard deviations for the fixed finalists, with a separate baseline row.",
              "- `online-cases.md`: real tool sequences, exact feedback and selection before/after the numeric update.",
              "- `training-seed-summary.csv` and `training-seeds.tex`: separate training/scoring-seed means and sample standard deviations, including seed 4242.",
              "- `candidate-bank.pdf/png` and `replay-budget.pdf/png`: measured candidates and replay budget curves.",
              "- Ignored run directory: full confusion matrices, per-sample predictions, checkpoints, prompts, responses, tool logs, notes and the global budget ledger."]
    lines += ["", "## Finite-bank reference (post hoc)", "",
              "The reference below is computed after the bank is measured and is never disclosed to the controllers.",
              "It is an optimum only within this enumerated candidate bank, not the full compression design space."]
    for profile, selected in oracle.items():
        if selected.get("candidate_id"):
            optimum = next(r for r in complete if r["candidate_id"] == selected["candidate_id"])
            lines.append(f"For {profile}, the bank's best feasible candidate is {selected['candidate_id']}, with P_avg {optimum['metrics']['p_avg']:.6f}, EOpp1 {optimum['metrics']['eopp1']:.6f}, and {optimum['cost']['inference_bytes']/BASELINE_BYTES:.4f} times baseline storage.")
        else:
            lines.append(f"For {profile}, no feasible candidate is available in the measured bank; the least normalized violation is {selected.get('violation', 'unavailable')}. Constraint bounds are not relaxed.")
    lines += ["", "## Observed search and training-seed behavior", ""]
    for a in aggregates:
        if a["sessions"]:
            lines.append(f"For {a['profile']}, {a['controller']} completed {a['completed_sessions']}/{a['sessions']} sessions with {a['feasible_sessions']}/{a['sessions']} completed feasible selections, median feasible storage ratio {display(a['median_feasible_storage_ratio'],4)}, and {display(a['mean_queries'],2)} queried candidates on average.")
    f_comparison = {r["controller"]: r for r in aggregates if r["profile"] == "F"}
    if all(f_comparison[c]["sessions"] == 3 for c in ("tpe", "agent")):
        lines.append(f"For F, TPE's median best-observed violation was {f_comparison['tpe']['median_violation']:.6f}, compared with {f_comparison['agent']['median_violation']:.6f} for the Agent. The Agent is not a uniform winner across the two requests.")
    lines.append("Fewer queried models do not establish lower end-to-end latency: API planning overhead is recorded separately and is not part of the charged model-time axis.")
    for row in seed_rows:
        lines.append(f"For {row['candidate_id']}, U feasibility held on {row['U_additional_seed_feasible_runs']}/{row['additional_seed_count']} additional training/scoring seeds and F feasibility on {row['F_additional_seed_feasible_runs']}/{row['additional_seed_count']}; the selected seed 4242 is excluded from these two counts.")
    if seed_rows:
        lines.append("A successful validation selection at one training seed is therefore not a guarantee that a fresh recovery run will satisfy the same fairness bound.")
    if test_rows:
        baseline_test = next((r for r in test_rows if r["model"] == "baseline"), None)
        if baseline_test:
            compressed = [r for r in test_rows if r["model"] != "baseline"]
            violations = sum(r["eopp1"] > BASELINE_D for r in compressed)
            lines += ["", "## Held-out test findings", "",
                f"The test baseline has P_avg {baseline_test['p_avg']:.6f}, EOpp1 {baseline_test['eopp1']:.6f}, and overall accuracy {baseline_test['overall_accuracy']:.6f} on {baseline_test['samples']} images.",
                f"Of the {len(compressed)} fixed compressed-model test evaluations, {violations} exceeded the validation-defined U fairness ceiling of {BASELINE_D:.6f}; test observations did not change the chosen recipes.",
                "Validation feasibility did not transfer as an empirical fairness guarantee to this test partition."]
            for row in test_summary:
                if row["candidate_id"] != "baseline":
                    lines.append(f"For {row['candidate_id']}, the three-seed test mean changed P_avg by {(row['p_avg_mean']-baseline_test['p_avg'])*100:+.3f} percentage points, EOpp1 by {row['eopp1_mean']-baseline_test['eopp1']:+.6f}, and overall accuracy by {(row['overall_accuracy_mean']-baseline_test['overall_accuracy'])*100:+.3f} percentage points relative to the fixed test baseline.")
            lines.append("P_avg and overall accuracy weight groups/classes differently; a macro-precision gain is not an overall-accuracy gain. The reported short-recovery results do not establish stable fairness improvement or compression-only causality.")
    failures = [r for r in rows if r["session_status"] != "completed"]
    if failures:
        lines += ["", "## Retained controller failures", "",
                  "These are failed experimental outcomes, not omitted sessions or successful compression claims.", ""]
        for r in failures:
            lines.append(f"- {r['controller']} / {r['profile']} / seed {r['search_seed']}: {r['session_error']} ({r['api_requests']} requests; {r['completion_limit_hits']} completion-limit responses; {r['distinct_evaluations']} measured observations including initialization).")
    (destination / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"results_directory": str(destination), **summary}
