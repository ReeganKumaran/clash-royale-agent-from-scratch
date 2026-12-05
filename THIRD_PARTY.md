# Third-party components

| Component | How it is used | Shipped here? | Licence |
|---|---|---|---|
| [Tamoura/clash-royale-clone](https://github.com/Tamoura/clash-royale-clone) at commit `23b483e5c21b4473c32e2a4bbeaca3201c32b18a` (simulator + its built-in scripted bot) | Training and evaluation environment, and the imitation teacher. Used **unmodified**; `sim/server.ts` (ours) drives it | No. `scripts/setup_sim.sh` fetches it into `vendor/sim/` | The upstream repository has no licence file; we only fetch and run it, never redistribute it |
| [hastylmao/Hasty-CR](https://github.com/hastylmao/Hasty-CR) (`tools/league/model.py`) | Architecture **ideas** only: board-as-tokens, card pointer + wait logit, 18×32 tile head, detached value head | No code or weights | MIT |
| PyTorch, NumPy, pandas, Matplotlib, Streamlit, Altair, OpenCV, Pillow, adbutils, PyAV | Libraries (pinned in `requirements.txt`) | Installed with pip | Their own |
| tsx | Runs the TypeScript simulator bridge | Installed with npm (`package-lock.json`) | MIT |
| scrcpy, adb | Phone screen capture and taps during live play | Installed by the user | Apache-2.0 |

No pre-trained gameplay or policy weights are used. The policy is trained from random initialisation in
this project; the two shipped checkpoints (`checkpoints/bc/final.pt`, `checkpoints/ppo/final.pt`) are its
own, with SHA-256 hashes in [`training_evidence/manifest.json`](training_evidence/manifest.json).
