# First-time git push

You currently have **two git situations**:

1. **`Gilead/`** (this workspace) — papers + notes + `Diff-Foley/` — **not a git repo yet**
2. **`Diff-Foley/.git`** — clone of `luosiallen/Diff-Foley` — **cannot push to upstream**

Recommended: **one repo on your GitHub** containing everything.

---

## Option A — One repo (recommended)

### 1. Create an empty repo on GitHub

Example: `https://github.com/<your-username>/gilead-summer-research`

Do **not** add a README on GitHub (keep it empty).

### 2. On your Mac

```bash
cd /Users/kaziruslanrahman/Documents/Gilead

# Remove nested git so Diff-Foley becomes a normal folder
rm -rf Diff-Foley/.git

git init
git add .
git commit -m "Initial summer research workspace: Diff-Foley setup + papers + notes"

git branch -M main
git remote add origin https://github.com/<your-username>/gilead-summer-research.git
git push -u origin main
```

### 3. At the lab

```bash
git clone https://github.com/<your-username>/gilead-summer-research.git
cd gilead-summer-research/Diff-Foley
bash scripts/setup_lab_env.sh
conda activate difffoley
python scripts/download_checkpoints.py
cd inference && python run_gen.py
```

---

## Option B — Diff-Foley fork only (papers stay local)

Keep papers on your Mac; push only code changes to a Diff-Foley fork.

```bash
cd /Users/kaziruslanrahman/Documents/Gilead/Diff-Foley
git remote rename origin upstream
git remote add origin https://github.com/<your-username>/Diff-Foley.git
git add SETUP_NOTES.md .gitignore requirements-inference.txt scripts/ inference/run_gen.py docs/
git commit -m "Add lab setup, inference script, and project notes"
git push -u origin main
```

Copy `PROJECT_CONTEXT.md` into `Diff-Foley/docs/` manually if you use this option.

---

## What gets pushed vs not

| Included in git | Excluded (.gitignore) |
|-----------------|------------------------|
| Source code, configs, demo videos | `inference/diff_foley_ckpt/` (~6 GB) |
| README, SETUP_NOTES, PROJECT_CONTEXT | `inference/generate_samples/` |
| PDF papers (~50 MB total) | `__pycache__`, `.DS_Store` |
| Setup scripts | Cursor chat history (not a file in repo) |

---

## Cursor on a new machine

1. Clone your repo
2. Open folder in Cursor
3. Start a new chat and say: **"Read README.md and PROJECT_CONTEXT.md and continue the Diff-Foley lab setup"**

That replaces carrying over chat history.
