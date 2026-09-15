# FairCompressAgent

A terminal assistant for inspecting model structure, reviewing fairness metrics, and planning model compression.

The interactive CLI creates compression previews and Markdown reports. A preview records a proposed configuration; it does not produce a compressed checkpoint. Baseline evaluation requires compatible local data and weights and an explicit request.

## Repository structure

| Path | Purpose |
| --- | --- |
| [src/faircompressagent/](src/faircompressagent/) | Python package and CLI entry point |
| [configs/](configs/) | Portable configuration templates |
| [scripts/](scripts/) | Validation, auditing, and artifact utilities |
| [tests/](tests/) | Automated tests |
| [.github/workflows/](.github/workflows/) | CI configuration |
| [pyproject.toml](pyproject.toml) | Package metadata, dependency constraints, and CLI registration |
| [.gitignore](.gitignore) | Local configuration, credentials, caches, and generated-file exclusions |

For code review, start with [cli.py](src/faircompressagent/cli.py), then [agent.py](src/faircompressagent/agent.py) for the tool-calling loop and [domain.py](src/faircompressagent/domain.py) for local operations. [schemas.py](src/faircompressagent/schemas.py) defines validated inputs and state; [session.py](src/faircompressagent/session.py) handles persistence; [report.py](src/faircompressagent/report.py) generates reports. Data loading, inference, and metric calculations live in `data.py`, `evaluation.py`, and `metrics.py`.

## Requirements and installation

Use **Python 3.11–3.13**. The base package depends on NumPy, smolagents, the OpenAI SDK, Pydantic, and Rich. Optional evaluation adds Pillow, PyTorch, and Torchvision; development adds pytest. Exact version constraints are in [pyproject.toml](pyproject.toml).

Run these commands from the repository root.

**Windows / PowerShell:**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m faircompressagent --demo
```

**Linux or macOS / bash or zsh:**

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m faircompressagent --demo
```

The bundled demo needs no dataset, checkpoint, or PyTorch. It loads saved aggregate metrics without running inference. Natural-language tool use requires a configured model endpoint.

## CLI usage

With the virtual environment activated:

```text
fca --demo
fca
fca --resume "runs/SESSION_DIR"
fca --help
```

`fca` creates an empty session; `--demo` starts with bundled metrics. `--resume` restores a complete saved session without automatically evaluating a model or calling an API. `python -m faircompressagent` is equivalent to `fca`.

| Session command | Purpose |
| --- | --- |
| `/help` | List commands and an example request |
| `/api` | Configure or disable the model endpoint |
| `/setup` | Set local data and checkpoint paths before a baseline is saved |
| `/requirements` | Set numeric utility, fairness, and storage bounds |
| `/status` | Inspect saved metrics, requirements, and previews |
| `/report` | Export the session's Markdown report |
| `/quit` | Save and exit |

After configuring a model in a demo session, try: `Inspect the largest layers and suggest a compression preview.` Use `/requirements` to set hard bounds: utility loss uses percentage points, fairness bounds use fractions from 0 to 1, and storage uses MiB. A general preference in prose does not set a numeric bound.

### Model connection

Use `/api` to enter an OpenAI-compatible Chat Completions base URL and a model ID with tool/function-calling support. The CLI requests the API key through hidden input on first use; an endpoint without authentication can use an empty key.

Alternatively, set these variables in the process environment before starting the CLI:

| Variable | Purpose | Fallback alias |
| --- | --- | --- |
| `FCA_BASE_URL` | API base URL, including `/v1` if required | `OPENAI_BASE_URL` |
| `FCA_MODEL` | Model ID served by the endpoint | `OPENAI_MODEL` |
| `FCA_API_KEY` | Runtime API credential | `OPENAI_API_KEY` |

The interactive CLI does not automatically load `.env` files. Keys are kept in memory and registered for log redaction; enter them through hidden input or environment variables. Local commands such as `/status` and `/report` work without an API connection. If a request was saved before API configuration, send it again after configuring `/api`.

### Optional local evaluation

```text
python -m pip install -e ".[evaluation]"
fca --device cpu --batch-size 64 --workers 0
```

In the new session, use `/setup`, configure `/api`, then explicitly request baseline evaluation. The accepted dataset layout and checkpoint architecture are defined in [data.py](src/faircompressagent/data.py) and [evaluation.py](src/faircompressagent/evaluation.py); other formats require adapters. Use a new session to evaluate a different model or dataset after a baseline has been saved.

`--device auto` selects available CUDA or falls back to CPU. CUDA requires a compatible PyTorch build and driver. Use CPU on macOS; this version has no MPS evaluation path.

## Saved files

New sessions are stored under `runs/` by default; `--output-dir PATH` changes the parent directory.

| Session path | Contents |
| --- | --- |
| `session.json` | Configuration, requirements, previews, and request history |
| `profile.json`, `metrics.json` | Model structure and saved metrics |
| `calls/`, `turns/`, `tools/` | API, conversation, and tool records |
| `diagnostics/` | Local evaluation error details |
| `work/` | Text notes accessible to the assistant |
| `report.md` | Generated Markdown report |

Keep the complete session directory when moving or resuming it. Dataset and checkpoint paths refer to external files. The assistant's text-file tools are limited to the session's `work/` directory.

## Development

```text
python -m pip install -e ".[dev]"
python -m pytest
```

Tests that require optional packages skip when those packages are unavailable. API tests use mocked transport. CI configuration is available in [.github/workflows/tests.yml](.github/workflows/tests.yml).

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `fca` is not found or imports fail | Activate the environment used for installation, or invoke its Python with `-m faircompressagent`. Check `python --version` and reinstall with `python -m pip install -e .` from the repository root. |
| Requests are saved without a model response | Configure `/api` and resend the request. Set process environment variables before launching; `.env` is not loaded automatically. |
| Authentication, model, or tool-call errors | Check the API base URL, model ID, and key; confirm the selected model supports tool calls. Use `/api` to update connection settings. |
| Hidden key input is unavailable | Set `FCA_API_KEY` in the process environment before launching. |
| PyTorch is missing or CUDA is unavailable | Install the evaluation extra in the same environment. Select `--device cpu` for a new session, or install a compatible CUDA build. |
| Data or checkpoint validation fails | Inspect the session's `diagnostics/`, correct paths with `/setup`, and check the loaders' expected formats. |
| A saved session cannot be resumed | Pass the session directory to `--resume` and check that its JSON and metric files are present and readable. |

## License

Copyright (C) 2026 Yuanbo Guo.

Licensed under the GNU Affero General Public License, version 3 only (SPDX: `AGPL-3.0-only`). See [LICENSE](LICENSE).
