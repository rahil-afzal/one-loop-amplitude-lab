# One-Loop Amplitude Lab

One-Loop Amplitude Lab runs step-by-step derivations of scattering amplitudes, records
the work, and applies deterministic checks where a checker is available. Derivations use
the role-based model router by default; it discovers available models from the configured
OpenAI-compatible gateway and routes derivation, audit, and utility requests.

> **Important:** an AI audit is not a mathematical proof. Read the run status and checks
> before relying on a result.

## 1. Open the project

In PowerShell, go to the repository folder:

```powershell
cd D:\GitHub\one-loop-amplitude-lab
```

Use the Python environment already configured for this project. If the project has not
been installed in that environment yet, install the package and its AI-provider client
once:

```powershell
python -m pip install -e ".[openai-compatible]"
```

The project requires Python 3.10 or newer. To see the available commands:

```powershell
python -m amplitude_lab --help
```

## 2. Choose a task

| Task ID | What it derives |
|---|---|
| `phi4_dim4` | One-loop scattering amplitude for a massless real scalar |
| `massive_scalar_2to2` | One-loop scattering amplitude for identical massive scalars |
| `qed_compton` | Tree-level spin-averaged QED Compton scattering |
| `qed_ee_mumu` | Tree-level electron-positron annihilation to muons |
| `qed_vacpop_dim4` | One-loop QED photon vacuum polarization |
| `scalar_eft_one_loop_amplitudes` | One-loop dim-4, dim-6, and dim-8 amplitudes for both scalar channels |

Print a task's instructions without running an AI derivation:

```powershell
python -m amplitude_lab task --task qed_compton
```

Replace `qed_compton` with another task ID from the table.

## 3. Set up AI access

Derivations need an OpenAI-compatible provider. Copy the example configuration:

```powershell
Copy-Item .env.example .env
```

Open `.env` and set your gateway API key. The default router profile uses `api.tokens.bd`:

```dotenv
TOKENS_BD_API_KEY=your-provider-api-key
TOKENS_BD_BASE_URL=https://api.tokens.bd/v1
```

Keep `.env` private; never commit API keys. `OPENAI_API_KEY` and `OPENAI_BASE_URL` are
accepted as generic OpenAI-compatible aliases. The router profile and model ID overrides
are documented in `configs\tokens_bd_flash.json`.

Role defaults (see `configs\tokens_bd_flash.json`):

| Role | Model | Output cap | Notes |
| --- | --- | --- | --- |
| `deriver_primary` | `google/gemini-3.8-flash` | 65,536 | escalation family switch after repeated rejections |
| `deriver_escalation` | `deepseek/deepseek-v4.1-flash-1214` | 131,072 | consensus partner and escalation |
| `auditor_pool` | `claude-haiku-5-5`, `qwen/qwen-3.8-flash`, `hy4-flash` | 65,536 | `qwen` is preferred for the consensus referee |
| `utility` | `z-ai/glm-5.3-flash` | 8,192 | JSON checkpoint repair only; never a derivation fallback |

`context_window` (1,000,000) is tracked separately from `max_tokens`; the gateway is
never sent `max_tokens = 1000000`.

### Model discovery and custom router config

Every derivation automatically discovers model IDs from `/models` and resolves the
built-in role aliases. Checking the catalog beforehand is optional:

```powershell
python -m amplitude_lab derive --list-models
python -m amplitude_lab derive --verify-models
```

To customize model IDs, families, aliases, or per-role gateway settings, pass
`--router-config configs\tokens_bd_flash.json` or set `MODEL_ROUTER_CONFIG`. Model IDs can
vary by account; `--verify-models` performs a strict preflight and lists the gateway's exact
IDs when a configured model cannot be resolved. Each role has its own `max_tokens` output
cap, tracked separately from the 1,000,000-token `context_window`; HTTP 400 token-limit
errors halve the output cap once before failing over. Without a custom config, the built-in
`tokens.bd` role profile is used.

## 4. Run a derivation

For example, to run QED Compton scattering and save the run under the repository's
`runs` folder on D::

```powershell
python -m amplitude_lab derive --task qed_compton
```

The output directory defaults to the repository's `runs` folder, so `--output-dir` is
optional when running from this checkout. Other examples:

```powershell
python -m amplitude_lab derive --task phi4_dim4
python -m amplitude_lab derive --task massive_scalar_2to2
python -m amplitude_lab derive --task qed_ee_mumu
python -m amplitude_lab derive --task qed_vacpop_dim4
python -m amplitude_lab derive --task scalar_eft_one_loop_amplitudes
```

Useful options:

```powershell
# Print machine-readable progress events
python -m amplitude_lab derive --task qed_compton --jsonl-events

# Allow up to four correction attempts per step
python -m amplitude_lab derive --task qed_compton --max-step-retries 4

# Both scalar EFT amplitudes (default); output is isolated by channel
python -m amplitude_lab derive --task scalar_eft_one_loop_amplitudes --channel both --output-dir D:\GitHub\one-loop-amplitude-lab\runs

# Only phi1 phi1 -> phi1 phi1
python -m amplitude_lab derive --task scalar_eft_one_loop_amplitudes --channel A1 --output-dir D:\GitHub\one-loop-amplitude-lab\runs

# Only phi1 phi2 -> phi1 phi2
python -m amplitude_lab derive --task scalar_eft_one_loop_amplitudes --channel A12 --output-dir D:\GitHub\one-loop-amplitude-lab\runs
```

`--channel` is case-insensitive and accepts `both`, `A1`, or `A12`; aliases include
`all`, `1`, `phi1phi1`, `12`, and `phi1phi2`. The channel tag is included in each run
folder so single-channel and two-channel outputs cannot overwrite one another. The task
command also accepts `--channel` to print the matching workflow instructions.

See `python -m amplitude_lab derive --help` for all options.

If a streamed provider response is interrupted, the harness retries the complete request
up to two more times with a short backoff. Chunks from an interrupted attempt are
discarded, so they cannot be duplicated or mixed into the derivation. For this reason,
streamed text is shown after a full attempt completes rather than as each chunk arrives.

## 5. Find and read the results

Each run gets its own timestamped folder under `runs`, for example:

```text
runs/
└── 20261211-090429-qed_compton-agent/
```

Start with these files:

| File | How to use it |
|---|---|
| `report.html` | Open in a browser for the formatted derivation, contents links, checkpoints, and audit history. It loads math rendering from a CDN, so an internet connection is needed to render equations. |
| `derivation.md` | Read the accepted derivation in Markdown. It includes a contents list and omits machine-only checkpoint data. |
| `result.md` | Check the run outcome, deterministic checks, and final report. |
| `response.md` | Read the generated response. |
| `run.json` | Inspect structured run information, accepted steps, checkpoints, and attempts. |
| `checkpoints.json` | Inspect the saved workflow state, useful when a run is interrupted or fails. |
| `steps.md` | Review accepted steps and their audit summaries. |

The command prints the run folder and report paths when it finishes. A run can also be
opened directly by pasting its `report.html` path into your browser's address bar.

## 6. Understand the run status

- **`completed_verified`** — the configured deterministic checks passed.
- **`completed_unverified`** — the workflow completed, but no applicable deterministic
  verifier confirmed the final result.
- **`failed`** or another incomplete status — a step, provider request, or workflow
  operation did not complete successfully. Read `result.md` and `checkpoints.json` for
  details; do not treat a partial derivation as verified.

An AI audit and deterministic verification are different: the AI reviews reasoning and
scope, while Python checkers validate only the properties they explicitly implement.

## 7. Verify a saved response

For tasks supported by the final-answer verifier, pass the run's response file:

```powershell
python -m amplitude_lab verify "runs\RUN_FOLDER\response.md"
```

Replace `RUN_FOLDER` with the timestamped folder name. The verifier reports whether its
configured checks pass; it does not certify physics that is outside those checks.

## 8. Run the tests

```powershell
python -m pytest
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and validation rules.
