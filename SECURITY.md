# Security

CR Agent is an offline system: a PyTorch policy, a local simulator, a Streamlit dashboard and an
Android phone driven over USB. It has no user accounts, stores no personal data, needs no secrets
and calls no external AI APIs. The public copy of the dashboard is read-only.

## Supported versions

Only the latest commit on `main` is supported; fixes are made there.

## Reporting a vulnerability

Please report privately through GitHub's **private vulnerability reporting**
(the repository's *Security* tab → *Report a vulnerability*). Do not open a public issue for a
security problem. We aim to acknowledge a report within 48 hours and to ship a fix or a mitigation
within 7 days, and we credit reporters who want to be credited.

## Trust boundaries

| Input | Trusted? | How it is handled |
|---|---|---|
| Checkpoint files (`*.pt`) | No | One loader: `.pt` inside the repo only, at most 64 MB, `torch.load(weights_only=True)`, state dict must map names to tensors, architecture config validated (types, bounds, `d % heads`, parameter budget computed on the `meta` device before anything is allocated) |
| Screen readings from the phone | No | Containers and types checked, numbers clamped, unknown or malformed card ids dropped, unit list capped (`sanitize_state`) |
| `runs/*.json*` read by the dashboard | No | Size-limited reads (tail only for logs), every live-state field type- and range-checked (`sanitize_live_state`), card ids matched against a strict pattern, all HTML escaped |
| CLI arguments and `config/launcher.json` | No | Typed argparse validators; run names cannot leave `checkpoints/`; adb serials, tap coordinates, key codes and the app activity are validated before anything reaches `adb shell` |
| Commands sent to the simulator bridge | No | `sim/server.ts` validates every field and replies with an error message only (stack traces go to stderr); deck card ids must be the simulator's own keys (inherited names such as `constructor` are refused); a line on stdin longer than 1 MiB is dropped as it arrives and answered with one error; the bridge imports only the simulator's game modules |
| The simulator's source | Pinned | Fetched over https at an exact 40-character commit, installed with `npm ci --ignore-scripts` |

## Measures

| Risk | Measure | Where | Tested in |
|---|---|---|---|
| A tampered checkpoint runs code or exhausts memory when loaded | See *Trust boundaries*; there is exactly one `torch.load` call in the code base | `agent/common.py` (`load_checkpoint`, `validate_config`) | `tests/test_security.py`, `tests/test_checkpoints.py` |
| Writing outside the project folders | `--run` must be a plain name and `checkpoints/<run>` must resolve inside `checkpoints/`; result files must be plain `.json` names under `runs/` | `agent/common.py` (`run_name`, `run_dir`, `json_out_name`) | `tests/test_cli_arguments.py` |
| Shell injection through adb | adb runs from an absolute path with a list of arguments (no local shell); the strings that reach the device shell are validated serials, bounded integer coordinates, allow-listed key codes and a pattern-checked activity name | `live/device.py`, `live/launcher.py` | `tests/test_launcher.py`, `tests/test_devices.py` |
| HTML injection in the dashboard | The only raw HTML is the live-stream `<img>`: its URL is rebuilt from a validated scheme, a loopback host and a numeric port, and the alt text is escaped | `dashboard/data.py` (`safe_stream_url`), `dashboard/app.py` | `tests/test_dashboard.py`, `tests/test_dashboard_data.py` |
| A hosted dashboard starting processes | Phone controls are opt-in (`CR_DASHBOARD_CONTROLS=1`); `_start_match` re-checks the switch and refuses while a launcher or agent is already running | `dashboard/app.py`, `dashboard/data.py` | `tests/test_dashboard.py`, `tests/test_dashboard_data.py` |
| Two launchers or agents fighting over the phone | Lock files are created atomically (the pid is written to a private file, then hard-linked into place, so a lock never exists without its pid); stale locks from crashed runs are recovered; both the launcher and the live agent take one | `live/locks.py` (`acquire_pidfile`), `live/launcher.py`, `live/play.py` | `tests/test_locks.py`, `tests/test_live_session.py` |
| Local video stream abused by a web page | Loopback only; requests must carry a loopback `Host` header (blocks DNS rebinding); `<img>` embeds from other sites are refused (`Sec-Fetch-Site` plus a loopback `Origin`/`Referer` check); at most 4 viewers, enforced before a thread is started; write timeout; `nosniff` / `no-store` headers; shut down on exit | `live/stream.py` (`Streamer`) | `tests/test_stream.py` |
| Resource leaks on errors | Simulator workers are shut down if start-up fails part-way and in a `finally` during training; capture, tap shell and stream server are closed on exit | `sim/env.py`, `agent/train_ppo.py`, `live/play.py` | `tests/test_pipeline.py`, `tests/test_live_session.py` |
| Vulnerable or swapped dependencies | Exact version pins (Python requirements, and `tsx` in `package.json` with a lockfile integrity hash per package); CI runs `pip-audit` (pinned) on every requirements file and `npm audit`; every GitHub Action is pinned to a full commit SHA; workflows run with a read-only token and checkouts do not keep it (`persist-credentials: false`) | `requirements*.txt`, `package-lock.json`, `.github/workflows/` | CI, `tests/test_security_audit.py` |
| Unsafe code patterns | `ruff` with the bandit (`S`) rules on, including the subprocess checks; each remaining subprocess call carries a one-line justification; CodeQL analyses the Python code, the TypeScript bridge and the workflows; a syntax-tree test bans `eval`, `exec`, `pickle.load`, `yaml.load`, `os.system`, `shell=True`, `allow_pickle=True` and any `torch.load` without `weights_only=True` | `pyproject.toml`, `.github/workflows/codeql.yml` | CI, `tests/test_security_audit.py` |
| Dashboard visitors seeing internals or forging requests | XSRF protection and CORS checks on, no static file serving, 1 MB upload limit (the app has no upload widget), error details hidden from the browser, developer toolbar options hidden | `.streamlit/config.toml` | `tests/test_security_audit.py` |
| Acting on a stale or changed screen | Just before each tap a fresh frame is checked again: enough elixir, the battle still on screen, and the chosen card still in its slot; a stalled video stream raises instead of serving a frozen frame | `live/play.py` (`_commit_action`, `LiveSession.still_valid`), `live/device.py` | `tests/test_live_session.py` |
| Leaked secrets or personal data | No secrets exist; `.env` files are git-ignored; a local home-directory path found in a training log was redacted (recorded in `training_evidence/manifest.json`) and the script that printed it now logs repo-relative paths only | `.gitignore` | `tests/test_security_audit.py` (token, private-key and home-path patterns over every tracked text file) |

Not done: Python requirements are pinned by version, not by hash (`pip --require-hashes`); the
Node lockfile does carry an integrity hash for every package. There is no secret-scanning job in
CI beyond the pattern test above. A fuller list of what is and is not covered is in
[`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md).

Dependabot is configured but its version-update pull requests are paused, because each one opens a
second branch and this submission must stay on a single branch; the CI audits above cover known
vulnerabilities on every push.

## Game terms of service

Automating Clash Royale can break Supercell's terms of service. The match launcher presses *Battle*
only while multiplayer is still locked (the tutorial); after that it opens **Training Camp** from the
menu and never presses *Battle*, which would start a multiplayer match (`live/launcher.py`, tested in
`tests/test_launcher.py` and `tests/test_devices.py`). Use a secondary account, Training Camp or
Friendly Battles only.
