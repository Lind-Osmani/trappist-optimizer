# Submission checklist

Run these commands from the repository root on `feature/nsga2-improvements`.
They are instructions for the final submission review; this checklist does not
execute Git history or remote operations.

## Verify the working tree and runtime

```bash
git status --short --branch
/Users/blertosmani/miniforge3/envs/trappist-esa/bin/python -m unittest discover -s tests -v
```

Expected test result: 36 tests passing.

## Verify evaluator integrity and evidence files

```bash
shasum -a 256 spoc-trappist-tour-trappist-tour-1679042673855.py
test "$(shasum -a 256 spoc-trappist-tour-trappist-tour-1679042673855.py | awk '{print $1}')" = \
  "8a94c049e709c5b59d98062feeeb08f4ceab25ce026561161b508fb28a2c0f7e"

test -f results/nsga2_seed42.json
test -f results/local_refinement_seed42.json
test -f results/figures/optimization_results.png
test -f results/figures/optimization_results.svg
```

The four evidence paths above are the actual saved experiment outputs. Do not
regenerate them during final review unless an intentional new experiment is
approved.

## Inspect the intended submission set

The `.gitignore` exceptions expose only the four evidence files under
`results/`; other generated results remain ignored.

```bash
git status --short --ignored
git check-ignore -v results/nsga2_seed42.json results/local_refinement_seed42.json \
  results/figures/optimization_results.png results/figures/optimization_results.svg
```

The four evidence paths should not be reported as ignored. The mixed NSGA-II
JSON remains ignored by design.

## Stage and inspect (after review approval)

```bash
git add README.md SUBMISSION_CHECKLIST.md environment.yml .gitignore \
  plot_results.py tests/test_plot_results.py \
  results/nsga2_seed42.json results/local_refinement_seed42.json \
  results/figures/optimization_results.png \
  results/figures/optimization_results.svg

git diff --cached --check
git diff --cached --stat
git diff --cached -- README.md SUBMISSION_CHECKLIST.md environment.yml .gitignore
```

Confirm that no optimization source, evaluator source, unrelated result, or
personal environment file is staged.

## Commit and push (only after explicit approval)

```bash
git commit -m "docs: prepare reproducible TRAPPIST-1 submission"
git push origin feature/nsga2-improvements
```

Do not run the final two commands until the staged diff and evidence files have
been reviewed and approved.
