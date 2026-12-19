---
name: Bug Report
about: Report a numerical issue, crash, CLI bug, or dashboard problem in SwiftFoil
title: "[Bug]: "
labels: bug
assignees: ""
---

## Summary
A clear and concise description of what went wrong.

## Reproduction
Provide the minimal command, Python snippet, or Streamlit steps to reproduce.

```bash
# Example:
python -m swiftfoil -n 2412 -a 4.0 -r 1e6 --no-amn
```

## Expected Behavior
What you expected to happen (e.g., convergence, expected Cl/Cd/Cm, or exit behavior).

## Actual Behavior / Logs
Paste the traceback, solver output, or screenshots (if using `app.py`).

```text
Paste output here
```

## Environment
- **OS:** (e.g., Windows 11, Ubuntu 24.04, macOS)
- **Python version:** (e.g., 3.12.x)
- **SwiftFoil version / commit:** (e.g., 1.0.0 / `1145dea`)
- **Solver mode:** (Pure-IBL `--no-amn` / Auto Hybrid / `--no-amn-fallback` / `--full-amn`)
- **AeroMoE_Net installed?** (Yes / No)
- **Key dependency versions:** (`numpy`, `scipy`, `numba`, `streamlit` if applicable)

## Additional Context
If applicable, attach or paste the airfoil `.dat` name, sweep parameters (`--aseq`/`--cseq`/`--mseq`/`--rseq`), transition settings (`--ncrit`, `-Tu`, `-ks`, `--xtr`), or flap/CST inputs.
