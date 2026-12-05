# Threat model

Scope: this repository as shipped. It runs on one laptop, optionally with one Android phone on USB,
and a read-only copy of the dashboard is hosted publicly. There are no accounts, secrets, user data
or network services other than the two local HTTP servers described below.

## Assets

- The laptop that runs training, the simulator and live play (code execution, files).
- The phone and the game account on it (taps are sent to it).
- The integrity of the shipped checkpoints and result files, which the dashboard displays.
- The CI token and the contents of the repository.

## Trust boundaries, threats and checks

| Boundary | Threat | Mitigation | Checked by |
|---|---|---|---|
| Checkpoint file (`*.pt`) | Code execution through pickle; memory exhaustion through a huge file or architecture; reading a file outside the repository | Single loader in `agent/common.py`: `.pt` inside the repository only, 64 MB limit, `torch.load(weights_only=True)`, tensor-only state dict, config validated and parameter count computed before allocation | `tests/test_security.py`, `tests/test_hardening.py`; `tests/test_security_audit.py` fails if a second `torch.load`, or one without `weights_only=True`, appears |
| Phone screen readings | Malformed or absurd perception output crashing the agent or producing an out-of-range tap; acting on a screen that has changed | `sanitize_state` clamps and type-checks; tap coordinates are bounded integers; a fresh frame is re-checked just before each tap | `tests/test_hardening.py`, `tests/test_live_session.py` |
| adb | Shell injection through a serial, activity name or coordinate; starting a multiplayer match | adb is run with an argument list (no local shell); serials, key codes, activity and coordinates are validated; the launcher opens Training Camp only | `tests/test_hardening.py`, `tests/test_devices.py` |
| Simulator subprocess (`sim/server.ts`) | Malformed command causing undefined behaviour; inherited property names accepted as card ids; unbounded memory from one long line; third-party install scripts; a moved simulator branch | Every field validated with bounds; own-property check on card ids; 1 MiB line limit; `npm ci --ignore-scripts`; simulator fetched over https at a 40-character commit that is verified after checkout | `tests/test_hardening.py`, `tests/test_sim.py`, `tests/test_security_audit.py` |
| Dashboard visitors | HTML injection through run files; a visitor starting processes; cross-site requests; tracebacks shown to visitors | Run files are size-limited, type- and range-checked, and escaped; phone controls need `CR_DASHBOARD_CONTROLS=1`; XSRF and CORS on; error details and developer toolbar hidden; local bind address | `tests/test_dashboard.py`, `tests/test_hardening.py`, `tests/test_security.py`, `tests/test_security_audit.py` |
| Local video stream (`live/stream.py`) | A web page on another site reading the phone video; DNS rebinding; thread exhaustion | Loopback bind, `Host` check, cross-site embed refusal, 4-viewer cap before a thread starts, write timeout, `nosniff` and `no-store` | `tests/test_hardening.py` |
| CI and dependencies | A moved action tag; a leaked token; a vulnerable or replaced package; script injection through workflow expressions | Actions pinned to commit SHAs; `contents: read` token; `persist-credentials: false`; exact version pins; `pip-audit` and `npm audit`; CodeQL for Python, TypeScript and workflows; expressions never appear in `run:` scripts | `tests/test_security_audit.py`, CI |
| Repository contents | Committed secrets or personal paths; unsafe calls added later | No secrets exist; `.env*` ignored; syntax-tree test bans `eval`, `exec`, `pickle.load`, `yaml.load`, `os.system`, `shell=True`, `allow_pickle=True` | `tests/test_security_audit.py`, ruff bandit rules |

## Residual risks

- Python packages are pinned by version, not by hash. A package replaced on the index under the same
  version would be installed. The Node lockfile has an integrity hash per package.
- The simulator is third-party code that runs in Node with the user's permissions. It is pinned to
  one commit and its install scripts are not run, but its source has not been audited line by line.
- `torch.load(weights_only=True)` relies on PyTorch's restricted unpickler being correct.
- Anyone with local access to the laptop can read the video stream and the run files, and can set
  `CR_DASHBOARD_CONTROLS=1`. Local users are trusted.
- The stream server speaks plain HTTP on loopback and sends a default `Server` header.
- The secret check is a pattern test over tracked files; it does not scan git history, and there is
  no dedicated secret-scanning job in CI.
- The training-evidence generator (`training_evidence/build_evidence.py`) reads a local dataset with
  `np.load`; pickled arrays are refused by NumPy's default, which the audit test keeps from being
  switched on.
- Automating the game may break its terms of service; see `SECURITY.md`.
