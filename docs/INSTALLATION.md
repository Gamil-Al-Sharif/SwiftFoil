# Installation Guide

[← Back to Documentation Index](INDEX.md)

SwiftFoil requires **Python >= 3.10** (tested on Python 3.10–3.13) and installs cleanly as a standard Python package with optional extras for the Streamlit web dashboard, test suite, offline HDF5 scripts, and the companion `AeroMoE_Net` neural initializer.

---

## 1. Core Installation

Clone the repository and install in editable mode (recommended so you can use bundled `Airfoils/`, `app.py`, and scripts directly):

```bash
git clone https://github.com/Gamil-Al-Sharif/SwiftFoil.git
cd SwiftFoil
pip install -e .
```

### Core Dependencies

These match `[project.dependencies]` in [`pyproject.toml`](../pyproject.toml) and [`requirements.txt`](../requirements.txt):

| Package | Minimum Version | Purpose |
| :--- | :--- | :--- |
| `numpy` | `>=1.24` | Array math and linear algebra |
| `scipy` | `>=1.10` | Splines, sparse LU (`splu`), `spilu`/`gmres`, interpolation |
| `numba` | `>=0.58` | LLVM JIT compilation of panel, IBL, and post-processing kernels |
| `matplotlib` | `>=3.7` | CLI plotting (`--plot`, `-o`) |
| `colorama` | `>=0.4` | Cross-platform colored CLI output (graceful ASCII fallback if absent) |

Verify the installation and console entry point (`swiftfoil = "swiftfoil.cli:main"`):

```bash
swiftfoil --help
# or equivalently:
python -m swiftfoil --help
```

> [!TIP]
> If you prefer installing dependencies without packaging, run `pip install -r requirements.txt` and invoke the CLI via `python -m swiftfoil`.

---

## 2. Optional Extras

Install one or more extras defined in [`pyproject.toml`](../pyproject.toml):

| Extra | Packages | Install Command | Use Case |
| :--- | :--- | :--- | :--- |
| `app` | `streamlit>=1.35`, `plotly>=5.18`, `pandas>=2.0` | `pip install -e ".[app]"` | Interactive Streamlit dashboard (`app.py`) |
| `dev` | `pytest>=8.0` | `pip install -e ".[dev]"` | Automated test suite (110 tests) |
| `scripts` | `h5py>=3.9` | `pip install -e ".[scripts]"` | Offline HDF5 research scripts in `scripts/` |
| `amn` | `aeromoe-net @ git+https://github.com/Gamil-Al-Sharif/AeroMoE_Net.git` | `pip install -e ".[amn]"` | Optional `AeroMoE_Net` hybrid warm-start & fallback |

Install everything except optional `AeroMoE_Net`:

```bash
pip install -e ".[app,dev]"
```

Install the complete environment including `AeroMoE_Net`:

```bash
pip install -e ".[app,dev,amn]"
```

---

## 3. Optional `AeroMoE_Net` Setup & Discovery

`AeroMoE_Net` is **strictly optional** and decoupled from SwiftFoil. It runs in pure NumPy/SciPy (zero PyTorch dependency) and provides:

1. **Boundary-layer initialization (`IBL+NN`)** — viscous-decambered `Ue_bal`, stagnation shift, and separated turbulent guesses when pure-math Newton direct solves fail.
2. **Pure surrogate fallback (`AeroMoE`)** — fast evaluations inside the trained domain `8e3 <= Re <= 3.5e7`, `0.0 <= Mach <= 0.80` when physics Newton is exhausted or when `--full-amn` is requested.

> [!NOTE]
> Without `AeroMoE_Net`, SwiftFoil still runs its full coupled panel + IBL physics solver (`90.77%` convergence / `839.4 ms` median in `cand19_dir_shift_ibl.json`, up to `91.37%` in `cand16_final_ibl.json` on the 672-point pure-IBL stress matrix). Pass `--no-amn` to silence discovery notices in standalone pure-IBL workflows.

### Discovery Order

`swiftfoil/neural_init.py` resolves `AeroMoE_Net` (looking for `AeroMoE_Net_super_engine_np.py` plus its `Models/` directory) in the following order:

```mermaid
flowchart TD
    A["Start _load_aeromoe_engine()"] --> B{"AEROMOE_NET_DIR set?"}
    B -->|No| C{"import aeromoe_net /<br/>AeroMoE_Net_super_engine_np?"}
    C -->|Found| OK["AeroMoE_Net Ready"]
    C -->|Not Found| D["Scan AeroMoE_Net_path.txt<br/>(repo root, then CWD)"]
    B -->|Yes| E["Scan AEROMOE_NET_DIR first,<br/>then AeroMoE_Net_path.txt"]
    D --> F["Scan sibling ../AeroMoE_Net/"]
    E --> F
    F --> G{"Found<br/>AeroMoE_Net_super_engine_np.py?"}
    G -->|Yes| OK
    G -->|No| H{"If AEROMOE_NET_DIR was set,<br/>try installed package import"}
    H -->|Found| OK
    H -->|Not Found| Off["Standalone Pure-IBL Mode<br/>(graceful notice when allowed)"]
```

### Three Ways to Connect `AeroMoE_Net`

#### Option A: Install via `pip` / Git (Recommended)

```bash
pip install -e ".[amn]"
# or directly:
pip install git+https://github.com/Gamil-Al-Sharif/AeroMoE_Net.git
```

#### Option B: Local Path Config (`AeroMoE_Net_path.txt`)

Copy [`AeroMoE_Net_path.example.txt`](../AeroMoE_Net_path.example.txt) to `AeroMoE_Net_path.txt` (gitignored) and write the path to your local clone:

```bash
# Linux / macOS
cp AeroMoE_Net_path.example.txt AeroMoE_Net_path.txt

# Windows (PowerShell)
Copy-Item AeroMoE_Net_path.example.txt AeroMoE_Net_path.txt
```

Example `AeroMoE_Net_path.txt` content:

```text
# Lines starting with # and blank lines are ignored.
# Relative paths are resolved relative to the config file directory.
/path/to/AeroMoE_Net
# Windows example:
# C:\path\to\AeroMoE_Net
```

#### Option C: Sibling Checkout or Environment Variable

Clone `AeroMoE_Net` next to `SwiftFoil`:

```text
parent-dir/
├── SwiftFoil/
└── AeroMoE_Net/
```

Or override temporarily via environment variable:

```bash
# Linux / macOS
export AEROMOE_NET_DIR=/path/to/AeroMoE_Net

# Windows (PowerShell)
$env:AEROMOE_NET_DIR = "C:\path\to\AeroMoE_Net"
```

### Verify `AeroMoE_Net` Detection

```bash
python -c "from swiftfoil import neural_init as ni; print('Available:', ni.is_aeromoe_available(), '| Dir:', ni.Neural_DIR, '| Models:', ni.MODELS_DIR)"
```

---

## 4. Numba JIT Compilation & Disk Caching

SwiftFoil compiles its hot panel, boundary-layer, separation-predictor, and post-processing kernels using Numba `@njit(cache=True)`.

- **First run:** Numba compiles kernels to LLVM machine code and writes `.nbc`/`.nbi` cache files inside `swiftfoil/__pycache__/`. Expect a one-time warmup delay of roughly **5–20 seconds** depending on CPU speed.
- **Subsequent runs:** Cached machine code loads almost instantly.
- **Streamlit web app (`app.py`):** Automatically invokes `warmup_numba()` (decorated with `@st.cache_resource`) once per server startup using a 60-panel NACA 0012 pass.
- **Parallel sweeps on Windows:** `cli.py` performs a lightweight 20-panel dummy solve on the main process before spawning `multiprocessing.Pool` workers so cached kernels exist before worker forks; each worker calls `numba.set_num_threads(1)` to avoid thread oversubscription.

> [!IMPORTANT]
> If you upgrade Python or Numba, or move the repository, stale `.nbc`/`.nbi` files may trigger recompilation automatically. You can force a clean cache rebuild by removing `swiftfoil/__pycache__`.

---

## 5. Windows UTF-8 Console Note

On Windows, legacy console code pages (e.g., `cp1252`) can raise `UnicodeEncodeError` when printing the Unicode block-character banner or progress icons. SwiftFoil handles this safely in two ways:

1. `swiftfoil/cli.py` attempts `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` and `sys.stderr.reconfigure(encoding="utf-8", errors="replace")` at import time.
2. `print_swiftfoil_banner()` wraps gradient printing in `try ... except UnicodeEncodeError:` and falls back to a pure-ASCII banner if needed.

SwiftFoil's full test suite (110/110) is verified with `PYTHONUTF8=0`. If your terminal still displays garbled box characters, enable UTF-8 for your session:

```powershell
# PowerShell
$env:PYTHONUTF8 = "1"
chcp 65001
```

---

## 6. Next Steps

- Run your first solve from the terminal: [CLI_GUIDE.md](CLI_GUIDE.md)
- Launch the dashboard (`streamlit run app.py` or `swiftfoil --gui`): [WEB_APP_GUIDE.md](WEB_APP_GUIDE.md)
- Embed SwiftFoil in Python scripts: [PYTHON_API_GUIDE.md](PYTHON_API_GUIDE.md)
- Verify your installation with the test suite:

```bash
python -m pytest tests/test_jacobians.py -v
```
