"""Interactive entry point; heavyweight imports occur only when needed."""

import argparse
import getpass
import math
import os
import sys
import warnings
from pathlib import Path

from . import __version__


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        prog="fca", description="Explore fairness-aware compression through natural language and local tools.",
        epilog="For real bounded compression experiments, use: fca experiment --help"
    )
    result.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    mode = result.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, metavar="SESSION_DIR", help="Resume without automatic evaluation or API requests")
    mode.add_argument("--demo", action="store_true", help="Reuse the bundled measured baseline; no dataset, checkpoint or Torch required")
    result.add_argument("--output-dir", type=Path, default=Path("runs"), help="New session parent directory (default: runs)")
    result.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="New session evaluation device")
    result.add_argument("--batch-size", type=int, default=64, help="New session validation batch size (default: 64)")
    result.add_argument("--workers", type=int, default=0, help="New session DataLoader workers (default: 0)")
    return result


def ask(console, prompt: str, default: str = "") -> str:
    console.print(prompt + (f" [{default}]" if default else "") + ": ", end="", markup=False)
    value = input().strip()
    return value if value else default


def optional_number(console, prompt, low, high=None, default=None):
    while True:
        hint = " (blank = disabled)" if default is None else " (blank = retain; '-' = clear)"
        display = "" if default is None else f" [{default:g}]"
        value = ask(console, prompt + hint + display)
        if value == "":
            return default
        if value == "-":
            return None
        try:
            number = float(value)
            if math.isfinite(number) and number >= low and (high is None or number <= high):
                return number
        except ValueError:
            pass
        console.print(f"Enter a finite number from {low:g}" + (f" to {high:g}." if high is not None else " or larger."), markup=False)


def ask_preferences(console, previous=None):
    from .schemas import Preferences

    previous = previous or Preferences()
    console.print("Optimization requirements (blank retains a displayed value; '-' clears it).")
    drop = optional_number(
        console, "Maximum P_avg loss in percentage points", 0, 100,
        None if previous.max_p_avg_drop is None else previous.max_p_avg_drop * 100,
    )
    fairness = optional_number(console, "Maximum EOpp1 as a fraction", 0, 1, previous.max_eopp1)
    storage = optional_number(
        console, "Maximum parameter storage in MiB", 1 / 2**20,
        default=None if previous.max_parameter_bytes is None else previous.max_parameter_bytes / 2**20,
    )
    goal = ask(console, "Efficiency goal in words (optional; '-' = clear)", previous.efficiency_goal)
    return Preferences(
        max_p_avg_drop=None if drop is None else drop / 100, max_eopp1=fairness,
        max_parameter_bytes=None if storage is None else round(storage * 2**20),
        efficiency_goal="" if goal == "-" else goal,
    )


def ask_api(console, previous=None):
    from .schemas import APISettings

    default_model = previous.model if previous else os.getenv("FCA_MODEL", os.getenv("OPENAI_MODEL", ""))
    hint = "blank = retain" if default_model else "blank = skip"
    model = ask(console, f"Planner model ID ({hint}; '-' = disable)", default_model)
    if not model or model == "-":
        return None
    default_url = previous.base_url if previous else os.getenv("FCA_BASE_URL", os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    while True:
        base_url = ask(console, "OpenAI-compatible base URL", default_url)
        try:
            return APISettings(base_url=base_url, model=model)
        except ValueError:
            console.print("Use an http(s) base URL with no credentials, query parameters or fragment.")


def read_key(console) -> str:
    value = os.getenv("FCA_API_KEY") or os.getenv("OPENAI_API_KEY")
    if value:
        console.print("Using the API key from the environment.")
        return value
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            return getpass.getpass("API key (hidden; blank for a key-free local endpoint): ").strip()
    except getpass.GetPassWarning:
        raise ValueError("Hidden key input is unavailable. Set FCA_API_KEY in the environment and try again.") from None


def show_baseline(session, console):
    from .report import fraction

    if not session.state.baseline_ready:
        console.print("No completed baseline is saved.")
        return
    evidence = session.evidence()
    metrics = evidence.metrics
    console.print(
        f"Full validation: {evidence.validation_samples:,} images | P_avg: {fraction(metrics['p_avg'])} | "
        f"EOpp1: {fraction(metrics['eopp1'])} | accuracy: {fraction(metrics['overall']['accuracy'])}",
        markup=False,
    )
    console.print(
        f"EOpp1 coverage: {len(metrics['eopp1_class_ids'])}/{evidence.num_classes} classes; "
        f"unknown group: {metrics['unknown_group_samples']}. Hardware latency/energy: unmeasured.",
        markup=False,
    )


def setup_task(session, console, args):
    from .schemas import TaskSpec

    if session.state.baseline_ready:
        console.print("This session has a baseline. Start a new fca session to evaluate another model or dataset.")
        return
    previous = session.state.task
    dataset = ask(console, "Dataset root containing train_score.csv, all_val.csv and dataset_images",
                  str(previous.dataset_dir) if previous else "")
    checkpoint = ask(console, "FP32 VGG-11/112 checkpoint", str(previous.checkpoint) if previous else "")
    if not dataset or not checkpoint:
        raise ValueError("Both paths are required. No task configuration was changed.")
    session.state.task = TaskSpec(dataset_dir=Path(dataset).expanduser().resolve(),
                                  checkpoint=Path(checkpoint).expanduser().resolve(),
                                  device=args.device, batch_size=args.batch_size, workers=args.workers)
    session.save()
    console.print("Local paths saved. Ask to evaluate full validation when ready. No evaluation has started.")


def session_menu(session, console, key=None, args=None):
    from .report import export_report, fraction

    args = args or parser().parse_args([])
    controller = None
    show_baseline(session, console)
    if session.state.mode == "demo":
        console.print("Demo reuses an archived measured baseline. No inference runs in this session.")
    console.print("Commands: /help /api /setup /requirements /status /report /quit")
    console.print("Enter a request. Compression tools produce execution previews.")

    def trace(name, status, result):
        message = f"  {name}: {status}"
        if status == "completed" and isinstance(result, dict):
            if "id" in result:
                message += f" ({result['id']})"
            elif "path" in result:
                message += f" ({result['path']})"
            elif "updated_preferences" in result:
                message += f" {result['updated_preferences']}"
            elif "metrics" in result:
                message += f" (P_avg={fraction(result['metrics']['p_avg'])}, EOpp1={fraction(result['metrics']['eopp1'])})"
            elif "layers" in result:
                message += f" ({len(result['layers'])} layers)"
            elif "previews" in result:
                message += f" ({len(result['previews'])} previews; candidates unmeasured)"
            elif "files" in result:
                message += f" ({len(result['files'])} text files)"
        elif status == "error":
            message += f" - {result}"
        console.print(session.redact(message), markup=False)

    try:
        while True:
            try:
                prompt = ask(console, "fca")
            except EOFError:
                export_report(session)
                return
            if not prompt:
                continue
            try:
                if prompt in {"/quit", "q"}:
                    console.print(f"Saved. Report: {export_report(session)}", markup=False)
                    return
                if prompt == "/help":
                    console.print("/api: endpoint and model; /setup: local model/data paths; /requirements: numeric bounds\n"
                                  "/status: baseline; /report: local Markdown export; /quit: save and exit\n"
                                  "Example: Analyze the largest layers, then preview FairLRF followed by FairQuantize.\n"
                                  "Text tools access work/ inside this session. They cannot execute code.")
                elif prompt == "/api":
                    if controller:
                        controller.close()
                        controller = None
                    session.state.api = ask_api(console, session.state.api)
                    key = None
                    session.save()
                    console.print("API settings saved. No request sent; the key is requested on first use.")
                elif prompt == "/setup":
                    setup_task(session, console, args)
                elif prompt == "/requirements":
                    session.state.preferences = ask_preferences(console, session.state.preferences)
                    session.state.current_plan_index = None
                    session.state.current_preview_id = None
                    session.save()
                elif prompt == "/status":
                    show_baseline(session, console)
                    console.print(f"Requirements: {session.state.preferences.model_dump()}", markup=False)
                    console.print(f"Saved previews: {len(session.state.previews)}. API: " +
                                  (session.state.api.model if session.state.api else "not configured"), markup=False)
                elif prompt == "/report":
                    console.print(f"Report: {export_report(session)}", markup=False)
                elif prompt.startswith("/"):
                    console.print("Unknown command. Use /help.")
                else:
                    session.state.feedback.append(session.redact(prompt))
                    session.state.current_plan_index = None
                    session.save()
                    if session.state.api is None:
                        session.write_record("turns", {"user": session.redact(prompt), "status": "unconfigured"})
                        console.print("Request saved. Configure /api, then send the request again.")
                    else:
                        if controller is None:
                            from .agent import AgentController
                            if key is None:
                                key = read_key(console)
                            session.add_secret(key)
                            controller = AgentController(session, key, trace=trace)
                        with console.status("Waiting for the Agent and local tools..."):
                            answer = controller.run(prompt)
                        console.print(answer, markup=False)
                export_report(session)
            except (OSError, ValueError, RuntimeError) as error:
                console.print(session.redact(f"Error: {error}"), markup=False)
                console.print("Saved work is available. Adjust /api or your request and continue.")
    finally:
        if controller:
            controller.close()


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "experiment":
        from .experiments.cli import main as experiment_main
        return experiment_main(arguments[1:])
    args = parser().parse_args(argv)
    if args.batch_size < 1 or args.workers < 0:
        parser().error("batch size must be positive and workers nonnegative")
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8")
    from rich.console import Console
    from .report import export_report
    from .schemas import APISettings, SessionState
    from .session import Session

    console = Console(highlight=False)
    session = None
    try:
        if args.resume:
            session = Session.load(args.resume)
            console.print(f"Resumed: {session.directory}. No evaluation or API call started.", markup=False)
        else:
            api = None
            model = os.getenv("FCA_MODEL") or os.getenv("OPENAI_MODEL")
            if model:
                api = APISettings(model=model, base_url=os.getenv("FCA_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1")
            session = Session.create(args.output_dir, SessionState(api=api))
            if args.demo:
                session.save_demo()
            console.print(f"FairCompressAgent | Session: {session.directory}", markup=False)
            export_report(session)
        session_menu(session, console, args=args)
        return 0
    except KeyboardInterrupt:
        if session:
            export_report(session)
            console.print(f'\nSaved. Resume with: fca --resume "{session.directory}"', markup=False)
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        console.print(session.redact(f"Error: {error}") if session else f"Error: {error}", markup=False)
        return 1
