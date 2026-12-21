# AGENTS.md — lam

`lam` ("Lobotomized Action Models") is a generic extension of LeRobot for custom
policy experiments. Keep it generic: **do not add RoboEval-specific model,
dataset, controller, or training code here.**

- The RoboEval-specific `smolvla_roboeval` policy and tests were moved to the
  sibling repo `../roboeval-sol` (on its `smolvla-roboeval` branch) and removed
  from this repo on branch `roboeval`.
- `main` is reserved for manual coding by the user; work on a feature branch and
  do not touch `main` unless explicitly asked. Autocommit on the active branch;
  do not push unless asked.
- Chosen solution architecture for RoboEval is the SmolVLA-based
  `smolvla_roboeval` model in `../roboeval-sol`, not pi0.5/pi05/OpenPI.
- Training/inference hardware: use the two RTX A4500 GPUs (`CUDA_VISIBLE_DEVICES=0,1`);
  avoid the RTX 3090 (host GPU 2) for training/inference.
- See `../roboeval-sol/AGENTS.md` for the full RoboEval architecture, hardware,
  data, scripted-controller, and off-policy training decisions.
