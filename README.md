# Gilead — Summer Research Workspace

**Student:** Kazi Ruslan Rahman  
**Project:** Training-free multimodal guidance for assistive video-to-audio generation  
**Advisor context:** Built on Diff-Foley; future work adds GRAM volume guidance + assistive evaluation.

This folder is the **main workspace**. Code lives in `Diff-Foley/`. Papers and proposal live at the top level.

---

## Quick start (lab GPU)

```bash
cd Diff-Foley
bash scripts/setup_lab_env.sh    # creates conda env + installs deps (Linux + CUDA)
conda activate difffoley
python scripts/download_checkpoints.py
cd inference && python run_gen.py
```

Full details: [`Diff-Foley/SETUP_NOTES.md`](Diff-Foley/SETUP_NOTES.md)

---

## Folder layout

| Path | What it is |
|------|------------|
| `Diff-Foley/` | Cloned upstream repo + our setup scripts, notes, and (later) GRAM guidance code |
| `Proposal_SGhose_Kazi-1.pdf` | Funded summer proposal |
| `2306.17203v1.pdf` | Diff-Foley paper |
| `2301.12503v3.pdf` | AudioLDM paper |
| `2509.24550v1.pdf` | MDG — training-free GRAM/volume guidance (AudioLDM) |
| `2604.23909v1.pdf` | AMAVA — our prior assistive V2A work |
| `PROJECT_CONTEXT.md` | Decisions + conversation carry-over for Cursor / new chats |

---

## What does **not** go in git

- **Checkpoints** (~6 GB) — download at the lab via `scripts/download_checkpoints.py`
- **Generated audio** — `Diff-Foley/inference/generate_samples/`
- **Cursor chat history** — stays on your machine; use `PROJECT_CONTEXT.md` instead

---

## Workflow: Cursor (Mac) → Lab (CUDA)

1. Edit code in Cursor on your Mac.
2. Commit and push this repo to **your** GitHub (not `luosiallen/Diff-Foley`).
3. At the lab: `git pull` → activate env → run.

See [`Diff-Foley/docs/GIT_PUSH.md`](Diff-Foley/docs/GIT_PUSH.md) for first-time push steps.

---

## Current milestone

- [x] Clone Diff-Foley, read papers, understand pipeline
- [ ] Run baseline inference on lab GPU (demo videos → `.wav`)
- [ ] Add GRAM volume guidance at inference time
- [ ] Assistive-scene evaluation

---

## For AI assistants (Cursor)

Read these first on a new machine or new chat:

1. `PROJECT_CONTEXT.md` — research decisions and what we tried
2. `Diff-Foley/SETUP_NOTES.md` — environment + code map + guidance hook points
