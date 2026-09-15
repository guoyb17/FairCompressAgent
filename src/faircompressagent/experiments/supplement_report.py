"""Measured supplementary results and per-request token accounting."""

from collections import Counter
from pathlib import Path
import json
import shutil
import statistics

from .protocol import BASELINE_BYTES, choose, requirements, file_hash
from .reporting import COLORS, csv_file, plots, session_row
from .store import RunStore, read_json


def token_rows(store):
    rows = []
    for path in sorted(store.root.rglob("calls/*.json")):
        record = read_json(path)
        request, response = record.get("request", {}), record.get("response", {})
        usage = response.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        completion, reasoning = usage.get("completion_tokens"), details.get("reasoning_tokens")
        relative = path.relative_to(store.root).as_posix()
        rows.append({"record": relative, "scope": relative.split("/")[0],
            "session": path.parent.parent.relative_to(store.root).as_posix(),
            "request_number": record.get("request_number"), "attempt": record.get("attempt"),
            "status": record.get("status"), "http_status": record.get("http_status"),
            "requested_model": request.get("model"), "actual_model": response.get("model"),
            "reasoning_effort": request.get("reasoning_effort"),
            "max_completion_tokens": request.get("max_completion_tokens"),
            "input_tokens": usage.get("prompt_tokens"), "completion_tokens": completion,
            "reasoning_tokens": reasoning, "total_tokens": usage.get("total_tokens"),
            "reasoning_metadata_exceeds_completion": reasoning is not None and completion is not None and reasoning > completion,
            "finish_reason": ";".join(str(c.get("finish_reason")) for c in response.get("choices", [])),
            "tool_calls": sum(len(c.get("message", {}).get("tool_calls") or []) for c in response.get("choices", [])),
            "seconds": record.get("seconds"), "raw_record_sha256": file_hash(path)})
    return rows


def token_summary(rows):
    completions = [r["completion_tokens"] for r in rows if r["completion_tokens"] is not None]
    return {"requests": len(rows), "responses_with_usage": len(completions),
        "api_or_protocol_errors": sum(r["status"] != "completed" for r in rows),
        "completion_limit_hits": sum("length" in r["finish_reason"].split(";") for r in rows),
        "maximum_completion_tokens": max(completions, default=None),
        "median_completion_tokens": statistics.median(completions) if completions else None,
        "total_reported_completion_tokens": sum(completions),
        "total_reported_input_tokens": sum(r["input_tokens"] for r in rows if r["input_tokens"] is not None),
        "reasoning_metadata_inconsistencies": sum(r["reasoning_metadata_exceeds_completion"] for r in rows),
        "finish_reasons": dict(Counter(r["finish_reason"] or "no_response" for r in rows)),
        "actual_models": sorted({r["actual_model"] for r in rows if r["actual_model"]}),
        "request_seconds": sum(r["seconds"] for r in rows if r["seconds"] is not None),
        "maximum_scope": "Observed completion_tokens includes provider-counted reasoning; this is not an estimate of uncensored token demand."}


def report(config, store):
    destination = Path(__file__).resolve().parents[3] / "docs/results" / store.root.name
    destination.mkdir(parents=True, exist_ok=True)
    paths = sorted((store.root / "search").glob("*/result.json"))
    states = [read_json(p) for p in paths]
    rows = [session_row(state, path.parent) for state, path in zip(states, paths, strict=True)]
    for row, state in zip(rows, states, strict=True):
        row["measurement_origin"] = "reused_reference" if "supplement_provenance" in state else "new_supplement_session"
    csv_file(destination / "controller-sessions.csv", rows)
    calls = token_rows(store)
    csv_file(destination / "api-requests.csv", calls)
    token_stats = {"all_supplement_requests": token_summary(calls),
        **{scope: token_summary([r for r in calls if r["scope"] == scope]) for scope in ("preflight", "search", "online")}}
    (destination / "token-usage.json").write_text(json.dumps(token_stats, indent=2) + "\n", encoding="utf-8")
    grouped_tokens = []
    for name in sorted({r["session"] for r in calls}):
        group = [r for r in calls if r["session"] == name]
        grouped_tokens.append({"session": name, **{k: v for k, v in token_summary(group).items() if not isinstance(v, (dict, list))}})
    csv_file(destination / "session-token-usage.csv", grouped_tokens)

    aggregates = []
    for profile in ("U", "F"):
        for controller in COLORS:
            group = [r for r in rows if r["profile"] == profile and r["controller"] == controller]
            feasible = [r for r in group if r["completed_with_feasible_selection"]]
            median = lambda values: statistics.median(values) if values else None
            aggregates.append({"profile": profile, "controller": controller, "sessions": len(group),
                "origin": "reused_reference" if controller in {"random", "tpe"} else "new_supplement_session",
                "completed": sum(r["session_status"] == "completed" for r in group), "feasible": len(feasible),
                "median_storage_ratio": median([r["storage_ratio"] for r in feasible]),
                "median_p_avg": median([r["p_avg"] for r in feasible]),
                "median_eopp1": median([r["eopp1"] for r in feasible]),
                "median_violation": median([r["violation"] for r in group if "violation" in r]),
                "mean_queries": statistics.mean(r["distinct_evaluations"] for r in group) if group else None,
                "api_requests": sum(r["api_requests"] for r in group),
                "completion_limit_hits": sum(r["completion_limit_hits"] for r in group)})
    csv_file(destination / "main-results.csv", aggregates)
    traces = []
    for state in states:
        for index, observation in enumerate(state["observations"], 1):
            selected = choose(state["observations"][:index], state["bounds"])
            traces.append({"controller": state["controller"], "profile": state["profile"], "search_seed": state["seed"],
                "query": index, "candidate_id": observation["candidate_id"], "session_status": state["status"],
                "charged_model_minutes": observation["cumulative_model_seconds"] / 60,
                "best_feasible_id": selected.get("candidate_id"), "violation": selected.get("violation"),
                **observation.get("metrics", {}), "storage_bytes": observation.get("cost", {}).get("inference_bytes")})
    csv_file(destination / "search-traces.csv", traces)
    paired = []
    for row in rows:
        if row["measurement_origin"] != "new_supplement_session":
            continue
        original_path = config.source_run / f"search/{row['controller']}-{row['profile']}-{row['search_seed']}/result.json"
        old = session_row(read_json(original_path), original_path.parent)
        paired.append({"profile": row["profile"], "controller": row["controller"], "search_seed": row["search_seed"],
            **{f"{label}_{key}": data.get(key) for label, data in (("original", old), ("supplement", row))
               for key in ("session_status", "candidate_id", "distinct_evaluations", "storage_ratio", "p_avg", "eopp1", "violation", "completion_limit_hits", "output_tokens")}})
    csv_file(destination / "original-vs-supplement.csv", paired)

    candidates = [read_json(p) for p in sorted((store.root / "bank-index").glob("*.json"))]
    plots(destination, candidates, states)
    online_rows = []
    for path in sorted((store.root / "online").glob("*/result.json")):
        state = read_json(path)
        row = session_row(state, path.parent)
        tool_records = [read_json(p) for p in (path.parent / "tools").glob("*.json")]
        completed_tools = {r["tool"] for r in tool_records if r["status"] == "completed"}
        row.update(feedback_applied=any(e["kind"] == "requirements_updated" for e in state["events"]),
            notes_and_report_tools_completed={"write_note", "read_note", "export_report"} <= completed_tools,
            model_origin="fresh_online_execution")
        online_rows.append(row)
        shutil.copyfile(path.parent / "report.md", destination / f"online-{state['profile']}-report.md")
    csv_file(destination / "online-cases.csv", online_rows)
    repetitions = []
    for path in sorted((store.root / "replication").glob("seed-*/*/result.json")):
        r = read_json(path)
        repetitions.append({"candidate_id": r["candidate_id"], "seed": r["seed"], "status": r["status"],
            "origin": "reused_measurement" if "supplement_provenance" in r else "new_model_execution", **r.get("metrics", {})})
    csv_file(destination / "replications.csv", repetitions)
    tests = []
    for path in sorted((store.root / "test").glob("*/test.json")):
        r = read_json(path)
        tests.append({"model": path.parent.name, "samples": r["samples"],
            "origin": "reused_measurement" if "supplement_provenance" in r else "new_evaluation",
            "p_avg": r["metrics"]["p_avg"], "eopp1": r["metrics"]["eopp1"],
            "overall_accuracy": r["metrics"]["overall"]["accuracy"], "eopp1_coverage": len(r["metrics"]["eopp1_class_ids"]),
            "inference_bytes": r["cost"]["inference_bytes"]})
    csv_file(destination / "test-results.csv", tests)

    frozen_finalists = store.root / "replication/frozen-finalists.json"
    finalist_count = len(read_json(frozen_finalists)["finalists"]) if frozen_finalists.exists() else 0
    new_rows = [r for r in rows if r["measurement_origin"] == "new_supplement_session"]
    stats = token_stats["all_supplement_requests"]
    summary = {"new_llm_sessions": len(new_rows), "new_llm_sessions_completed": sum(r["session_status"] == "completed" for r in new_rows),
        "new_llm_sessions_failed": sum(r["session_status"] == "failed" for r in new_rows), "reused_reference_sessions": len(rows) - len(new_rows),
        "online_sessions_completed": sum(r["session_status"] == "completed" for r in online_rows),
        "distinct_seed11_finalists": finalist_count, "replications": len(repetitions), "test_evaluations": len(tests),
        "new_model_hours": RunStore.used_seconds(store) / 3600, "combined_model_hours": store.used_seconds() / 3600,
        "maximum_observed_completion_tokens": stats["maximum_completion_tokens"],
        "completion_limit_hits": stats["completion_limit_hits"], "total_requests": stats["requests"]}
    finished = (len(new_rows) == 12 and all(r["session_status"] in {"completed", "failed"} for r in new_rows)
        and summary["online_sessions_completed"] == 2 and finalist_count > 0
        and len(repetitions) == 2 * finalist_count and all(r["status"] == "completed" for r in repetitions)
        and len(tests) == 1 + 3 * finalist_count)
    summary["status"] = ("finished_with_controller_failures" if summary["new_llm_sessions_failed"] else "complete") if finished else "in_progress_or_partial"
    store.save("summary.json", summary)
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    protocol = store.load("supplement-frozen.json")
    (destination / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    for name in ("source-snapshot.json", "source-snapshot.zip"):
        if (store.root / name).exists():
            shutil.copyfile(store.root / name, destination / name)
    (destination / "provider-model-metadata.json").write_text(json.dumps(store.load("preflight/model-metadata.json"), indent=2) + "\n", encoding="utf-8")
    fmt = lambda x: "--" if x is None else f"{x:.4f}"
    table = ["| Request | Controller | Completed | Feasible | Median storage | Median P_avg | Median EOpp1 | Median violation |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    tex = ["% Supplement: random/TPE reused; both LLM controllers newly run with the same provider-maximum settings.",
           r"\begin{tabular}{llrrrrrr}", r"\toprule", r"Request & Controller & Completed & Feasible & Storage & $P_{avg}$ & EOpp1 & Viol. \\", r"\midrule"]
    for r in aggregates:
        table.append(f"| {r['profile']} | {r['controller']} | {r['completed']}/{r['sessions']} | {r['feasible']}/{r['sessions']} | {fmt(r['median_storage_ratio'])} | {fmt(r['median_p_avg'])} | {fmt(r['median_eopp1'])} | {fmt(r['median_violation'])} |")
        tex.append(f"{r['profile']} & {r['controller']} & {r['completed']}/{r['sessions']} & {r['feasible']}/{r['sessions']} & {fmt(r['median_storage_ratio'])} & {fmt(r['median_p_avg'])} & {fmt(r['median_eopp1'])} & {fmt(r['median_violation'])} " + r"\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (destination / "main-results.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    lines = ["# Provider-maximum supplementary comparison", "", f"Status: {summary['status']}.", "",
        f"Both LLM controllers use the locally configured model with reasoning_effort={config.llm.reasoning_effort} and a completion allowance of {config.llm.max_completion_tokens} tokens, checked against the recorded provider maximum.",
        "Provider metadata records the supported reasoning settings and maximum output length.",
        "Temperature remains 0.2, search seeds remain 11/22/33, and each session retains its 12-candidate, 120-model-minute and 24-request limits.",
        "Tool calls remain serial, with at most 12 SDK steps per round and at most two rounds.",
        "The request timeout is 1,800 seconds; transient connection/429/5xx retries remain limited to two, counted against the request budget.",
        "The 40 real candidate measurements and 12 random/TPE reference sessions are reused with hashes; 12 LLM controller sessions are newly requested.",
        "The original results remain separately available and are not replaced by these runs.", "", *table, "",
        f"Across {stats['requests']} supplementary requests including preflight and online cases, the maximum reported completion length was {stats['maximum_completion_tokens']} tokens; {stats['completion_limit_hits']} responses ended with finish_reason=length.",
        f"Total reported completion tokens: {stats['total_reported_completion_tokens']}; input tokens: {stats['total_reported_input_tokens']}; API/protocol errors: {stats['api_or_protocol_errors']}.",
        "Completion counts include reasoning as defined by the provider; absent usage fields are retained as missing in api-requests.csv.",
        f"There were {stats['reasoning_metadata_inconsistencies']} responses whose reported reasoning-token count exceeded their completion-token count; these provider fields are preserved and not silently corrected.",
        "The observed maximum describes this finite set of requests, not a universally sufficient future limit.",
        "Any length-terminated response is censored and does not reveal how many tokens would have been needed to finish.", "",
        "The shared per-response allowance does not equalize total LLM compute; per-session requests, tokens and time are reported separately from replay model costs.",
        "This supplement changes reasoning effort and output allowance together, and uses the repaired one-shot instructions; it is not an isolated output-cap causal ablation.",
        "The F bounds are unchanged, and the entire frozen candidate bank has no F-feasible recipe; these runs cannot establish successful F-constrained optimization.",
        "Controller completion and feasible selection are reported separately; initialization fallback after a failed controller is not counted as successful planning.",
        "Three search seeds support descriptive comparisons, not a general claim of statistical superiority.", "",
        f"Seed-11 finalists: {finalist_count}; additional-seed records: {len(repetitions)}; fixed-test records: {len(tests)}; completed fresh online cases: {summary['online_sessions_completed']}.",
        "Existing matching finalist measurements are marked as reused; missing measurements are computed only after the validation-based finalist list is frozen.",
        f"New occupied model-job time: {summary['new_model_hours']:.4f} hours; combined original and supplementary time: {summary['combined_model_hours']:.4f} hours against the original 24-hour budget.",
        "API generation time is reported separately and is not GPU model-compression time.",
        "The results contain no FPGA latency/energy measurements or additional operating-system execution claims.", ""]
    (destination / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    fragment = ["% Supplementary experiment; one sentence per source line.",
        f"We repeat both LLM controllers with the locally configured model, reasoning effort {config.llm.reasoning_effort}, and a completion allowance of {config.llm.max_completion_tokens} tokens checked against the recorded provider maximum.",
        "The candidate bank, requirements, search seeds, candidate budget, and model-computation budget are unchanged; random and TPE reference trajectories are reused with explicit provenance.",
        f"The maximum observed completion length across {stats['requests']} supplementary API requests was {stats['maximum_completion_tokens']} tokens, including provider-counted reasoning, and {stats['completion_limit_hits']} responses were length-terminated.",
        "We report cumulative API tokens and request counts separately from model-computation costs because equal per-response limits do not imply equal total inference compute.",
        "The revised reasoning policy and repaired one-shot instructions prevent interpreting this comparison as an isolated output-limit ablation."]
    (destination / "experimental-setup.tex").write_text("\n".join(fragment) + "\n", encoding="utf-8")
    return {**summary, "report_directory": str(destination)}
