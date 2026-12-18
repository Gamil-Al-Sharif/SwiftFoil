"""
==============================================================================
FILE: mine_hdf5_diagnostics.py
PROJECT: SwiftFoil — High-Performance Coupled Aerodynamic Solver
DEVELOPER: Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazer
DEPARTMENT: Mechanical Engineering, Sana'a, Yemen
CONTACT: mely104haja@gmail.com
==============================================================================
MIT License
Copyright (c) 2022-2026 Gamil Abdullah Al-Sharif & Yahya Abdullah Al-Wazir
==============================================================================
DESCRIPTION:
    Stream master_unified_data.h5 to audit regimes and build balanced train/val IBL samples.
==============================================================================
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_H5 = Path(r"C:\Users\gamee\Desktop\XFOIL6.99\tr3\processed_unified_v3\master_unified_data.h5")
DEFAULT_VAL_SPLIT_CANDIDATES = [
    Path(r"C:\Users\gamee\Desktop\XFOIL6.99\tr3\Models\val_split_repaired_cst.npy"),
    REPO_ROOT / "Models" / "val_split_repaired_cst.npy",
]
DEFAULT_OUT_DIR = REPO_ROOT / "work_data"

CHUNK_SIZE = 50_000
TRAIN_TARGET = 150_000
VAL_TARGET = 30_000
SEED = 42

BIT_LAM_BUBBLE = 1 << 0   # H > 3.5 (laminar/interior separation bubble)
BIT_TE_SEP = 1 << 1       # H_te > 3.0 (trailing-edge turbulent separation)
BIT_LOW_RE = 1 << 2       # Re < 2.5e5
BIT_HIGH_MACH = 1 << 3    # M > 0.45
BIT_HIGH_CAMBER = 1 << 4  # |c_max| > 0.04
BIT_VALID = 1 << 5        # finite X and Y
BIT_REATTACH_BUB = 1 << 6 # H > 3.5 pre-Xtr and H_te <= 3.0

REGIME_NAMES = np.array(
    ["lam_bubble", "te_turb_sep", "low_re", "high_mach", "high_camber", "attached_baseline"]
)


def _find_val_split(cli_path: str | None) -> Path | None:
    if cli_path:
        p = Path(cli_path)
        return p if p.exists() else None
    for cand in DEFAULT_VAL_SPLIT_CANDIDATES:
        if cand.exists():
            return cand
    return None


def _compute_airfoil_split(
    h5_file: h5py.File,
    chunk_size: int,
    val_split_path: Path | None,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, int, str]:
    """Stream X[:, :18] in chunks to assign unique airfoil IDs and the 85/15 validation mask."""
    n_rows = int(h5_file["X"].shape[0])
    cst_rounded = np.empty((n_rows, 18), dtype=np.float32)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        cst_rounded[start:end] = np.round(h5_file["X"][start:end, :18], decimals=3)

    unique_csts, inverse_indices = np.unique(cst_rounded, axis=0, return_inverse=True)
    num_airfoils = int(len(unique_csts))
    del cst_rounded, unique_csts

    split_source = "grouped_cst_seed42"
    val_idx_unique = None
    if val_split_path is not None:
        loaded = np.load(val_split_path, allow_pickle=False)
        if loaded.ndim == 1 and len(loaded) > 0 and int(np.max(loaded)) < num_airfoils:
            val_idx_unique = np.asarray(loaded, dtype=np.int64)
            split_source = str(val_split_path)

    if val_idx_unique is None:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(num_airfoils)
        n_val_foils = max(1, int(round(0.15 * num_airfoils)))
        val_idx_unique = perm[:n_val_foils]

    val_mask = np.isin(inverse_indices, val_idx_unique)
    return inverse_indices.astype(np.int32), val_mask, num_airfoils, split_source


def _scan_regime_flags(
    h5_file: h5py.File,
    chunk_size: int,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Stream X and Y in 50k chunks to classify hard aerodynamic regimes without full RAM load."""
    n_rows = int(h5_file["X"].shape[0])
    flags = np.zeros(n_rows, dtype=np.uint8)
    xn = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 64, dtype=np.float32)))
    log_re_thresh = np.float32(np.log10(2.5e5))

    stats = {
        "n_rows": n_rows,
        "n_finite": 0,
        "n_missing_xtr_up": 0,
        "n_missing_xtr_lo": 0,
    }

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        xc = h5_file["X"][start:end]
        yc = h5_file["Y"][start:end]

        valid = np.all(np.isfinite(xc), axis=1) & np.all(np.isfinite(yc), axis=1)
        stats["n_finite"] += int(np.sum(valid))

        xtr_up = yc[:, 4]
        xtr_lo = yc[:, 5]
        stats["n_missing_xtr_up"] += int(np.sum(xtr_up < 0.0))
        stats["n_missing_xtr_lo"] += int(np.sum(xtr_lo < 0.0))

        bl = yc[:, 6:390].reshape(-1, 6, 64)
        h_lo = bl[:, 1, :]
        h_up = bl[:, 4, :]

        # Laminar / interior separation bubble (H > 3.5 upstream of transition or interior peak)
        pre_tr_up = (xtr_up[:, None] < 0.0) | (xn[None, 1:-1] <= xtr_up[:, None])
        pre_tr_lo = (xtr_lo[:, None] < 0.0) | (xn[None, 1:-1] <= xtr_lo[:, None])
        lam_bub = ((h_up[:, 1:-1] > 3.5) & pre_tr_up).any(axis=1) | (
            (h_lo[:, 1:-1] > 3.5) & pre_tr_lo
        ).any(axis=1)

        te_sep = (h_up[:, -1] > 3.0) | (h_lo[:, -1] > 3.0)
        reattach_bub = lam_bub & (~te_sep)
        low_re = xc[:, 22] < log_re_thresh
        high_mach = xc[:, 21] > 0.45
        high_camber = np.abs(xc[:, 28]) > 0.04

        c_flags = np.zeros(end - start, dtype=np.uint8)
        c_flags[lam_bub] |= BIT_LAM_BUBBLE
        c_flags[te_sep] |= BIT_TE_SEP
        c_flags[low_re] |= BIT_LOW_RE
        c_flags[high_mach] |= BIT_HIGH_MACH
        c_flags[high_camber] |= BIT_HIGH_CAMBER
        c_flags[valid] |= BIT_VALID
        c_flags[reattach_bub] |= BIT_REATTACH_BUB
        flags[start:end] = c_flags

    return flags, stats


def _select_balanced_indices(
    flags: np.ndarray,
    pool_mask: np.ndarray,
    target_n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select target_n unique row indices balanced across hard regimes + attached baseline."""
    valid_pool = pool_mask & ((flags & BIT_VALID) != 0)
    pool_idx = np.flatnonzero(valid_pool)
    if len(pool_idx) <= target_n:
        return np.sort(pool_idx)

    # Order strata from rarest to most common so rare regimes hit their quota cleanly.
    hard_bits = BIT_LAM_BUBBLE | BIT_TE_SEP | BIT_LOW_RE | BIT_HIGH_MACH | BIT_HIGH_CAMBER
    pf = flags[pool_idx]
    strata = [
        ("high_mach", (pf & BIT_HIGH_MACH) != 0),
        ("reattach_lam_bubble", (pf & BIT_REATTACH_BUB) != 0),
        ("attached_baseline", (pf & hard_bits) == 0),
        ("high_camber", (pf & BIT_HIGH_CAMBER) != 0),
        ("low_re", (pf & BIT_LOW_RE) != 0),
        ("te_turb_sep", (pf & BIT_TE_SEP) != 0),
        ("lam_bubble", (pf & BIT_LAM_BUBBLE) != 0),
    ]

    chosen_local = np.zeros(len(pool_idx), dtype=bool)
    base_quota = target_n // len(strata)

    for _, mask in strata:
        avail = np.flatnonzero(mask & (~chosen_local))
        take = min(base_quota, len(avail))
        if take > 0:
            picked = rng.choice(avail, size=take, replace=False)
            chosen_local[picked] = True

    remaining_needed = target_n - int(np.sum(chosen_local))
    if remaining_needed > 0:
        avail = np.flatnonzero(~chosen_local)
        picked = rng.choice(avail, size=min(remaining_needed, len(avail)), replace=False)
        chosen_local[picked] = True

    return np.sort(pool_idx[chosen_local])


def _extract_selected_rows(
    h5_file: h5py.File,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    airfoil_ids: np.ndarray,
    flags: np.ndarray,
    chunk_size: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Stream X and Y in 50k chunks and materialize only selected train/val rows."""
    n_rows = int(h5_file["X"].shape[0])
    n_tr, n_va = len(train_idx), len(val_idx)

    x_tr = np.empty((n_tr, 55), dtype=np.float32)
    y_tr = np.empty((n_tr, 390), dtype=np.float32)
    x_va = np.empty((n_va, 55), dtype=np.float32)
    y_va = np.empty((n_va, 390), dtype=np.float32)

    tr_ptr = 0
    va_ptr = 0
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)

        tr_hi = int(np.searchsorted(train_idx, end, side="left"))
        va_hi = int(np.searchsorted(val_idx, end, side="left"))
        if tr_hi == tr_ptr and va_hi == va_ptr:
            continue

        xc = h5_file["X"][start:end]
        yc = h5_file["Y"][start:end]

        if tr_hi > tr_ptr:
            loc = train_idx[tr_ptr:tr_hi] - start
            x_tr[tr_ptr:tr_hi] = xc[loc]
            y_tr[tr_ptr:tr_hi] = yc[loc]
            tr_ptr = tr_hi

        if va_hi > va_ptr:
            loc = val_idx[va_ptr:va_hi] - start
            x_va[va_ptr:va_va_end(va_hi)] = xc[loc] if False else yc[loc]  # placeholder avoided below
            va_ptr = va_hi


def _materialize_samples(
    h5_file: h5py.File,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    airfoil_ids: np.ndarray,
    flags: np.ndarray,
    chunk_size: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Stream X and Y in 50k chunks and extract selected train/val samples."""
    n_rows = int(h5_file["X"].shape[0])
    n_tr, n_va = len(train_idx), len(val_idx)

    x_tr = np.empty((n_tr, 55), dtype=np.float32)
    y_tr = np.empty((n_tr, 390), dtype=np.float32)
    x_va = np.empty((n_va, 55), dtype=np.float32)
    y_va = np.empty((n_va, 390), dtype=np.float32)

    tr_ptr = 0
    va_ptr = 0
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        tr_hi = int(np.searchsorted(train_idx, end, side="left"))
        va_hi = int(np.searchsorted(val_idx, end, side="left"))
        if tr_hi == tr_ptr and va_hi == va_ptr:
            continue

        xc = h5_file["X"][start:end]
        yc = h5_file["Y"][start:end]

        if tr_hi > tr_ptr:
            loc = train_idx[tr_ptr:tr_hi] - start
            x_tr[tr_ptr:tr_hi] = xc[loc]
            y_tr[tr_ptr:tr_hi] = yc[loc]
            tr_ptr = tr_hi

        if va_hi > va_ptr:
            loc = val_idx[va_ptr:va_hi] - start
            x_va[va_ptr:va_hi] = xc[loc]
            y_va[va_ptr:va_hi] = yc[loc]
            va_ptr = va_hi

    xn = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 64, dtype=np.float32)))
    train_bundle = {
        "X": x_tr,
        "Y": y_tr,
        "row_index": train_idx.astype(np.int64),
        "airfoil_id": airfoil_ids[train_idx],
        "regime_flags": flags[train_idx],
        "regime_names": REGIME_NAMES,
        "xn": xn,
    }
    val_bundle = {
        "X": x_va,
        "Y": y_va,
        "row_index": val_idx.astype(np.int64),
        "airfoil_id": airfoil_ids[val_idx],
        "regime_flags": flags[val_idx],
        "regime_names": REGIME_NAMES,
        "xn": xn,
    }
    return train_bundle, val_bundle


def _summarize_flags(label: str, f: np.ndarray) -> None:
    n = max(len(f), 1)
    hard_bits = BIT_LAM_BUBBLE | BIT_TE_SEP | BIT_LOW_RE | BIT_HIGH_MACH | BIT_HIGH_CAMBER
    counts = {
        "lam_bubble (H>3.5)": int(np.sum((f & BIT_LAM_BUBBLE) != 0)),
        "reattach_bubble": int(np.sum((f & BIT_REATTACH_BUB) != 0)),
        "te_turb_sep (H_te>3.0)": int(np.sum((f & BIT_TE_SEP) != 0)),
        "low_re (Re<2.5e5)": int(np.sum((f & BIT_LOW_RE) != 0)),
        "high_mach (M>0.45)": int(np.sum((f & BIT_HIGH_MACH) != 0)),
        "high_camber (|cmax|>0.04)": int(np.sum((f & BIT_HIGH_CAMBER) != 0)),
        "attached_baseline": int(np.sum((f & hard_bits) == 0)),
    }
    print(f"\n[{label}] N = {len(f):,}")
    for k, v in counts.items():
        print(f"  {k:<28s}: {v:>9,d} ({100.0 * v / n:5.2f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream and mine master_unified_data.h5 diagnostics.")
    parser.add_argument("--h5", type=str, default=str(DEFAULT_H5), help="Path to master_unified_data.h5")
    parser.add_argument("--val-split", type=str, default=None, help="Optional val_split_repaired_cst.npy path")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="Output directory for .npz samples")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--train-size", type=int, default=TRAIN_TARGET)
    parser.add_argument("--val-size", type=int, default=VAL_TARGET)
    args = parser.parse_args()

    h5_path = Path(args.h5)
    if not h5_path.exists():
        raise FileNotFoundError(f"Master HDF5 dataset not found: {h5_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_split_path = _find_val_split(args.val_split)

    t0 = time.perf_counter()
    with h5py.File(h5_path, "r") as hf:
        print(f"[*] Opened {h5_path} | X={hf['X'].shape} {hf['X'].dtype}, Y={hf['Y'].shape} {hf['Y'].dtype}")
        airfoil_ids, val_mask, num_airfoils, split_src = _compute_airfoil_split(
            hf, args.chunk_size, val_split_path, seed=SEED
        )
        print(
            f"[*] Airfoil-grouped 85/15 split: {num_airfoils:,} unique CST geometries | "
            f"val_rows={int(np.sum(val_mask)):,} ({100.0 * np.mean(val_mask):.2f}%) | source={split_src}"
        )

        flags, stats = _scan_regime_flags(hf, args.chunk_size)
        print(
            f"[*] Streamed {stats['n_rows']:,} rows in {args.chunk_size:,}-row chunks | "
            f"finite={stats['n_finite']:,} | missing_xtr_up={stats['n_missing_xtr_up']:,} | "
            f"missing_xtr_lo={stats['n_missing_xtr_lo']:,}"
        )
        _summarize_flags("FULL DATASET", flags)

        rng = np.random.default_rng(SEED)
        train_idx = _select_balanced_indices(flags, ~val_mask, args.train_size, rng)
        val_idx = _select_balanced_indices(flags, val_mask, args.val_size, rng)

        # Strict zero-leakage check between train and held-out validation geometries
        tr_foils = set(np.unique(airfoil_ids[train_idx]).tolist())
        va_foils = set(np.unique(airfoil_ids[val_idx]).tolist())
        overlap = tr_foils & va_foils
        assert len(overlap) == 0, f"Geometry leakage detected: {len(overlap)} shared airfoils!"

        train_bundle, val_bundle = _materialize_samples(
            hf, train_idx, val_idx, airfoil_ids, flags, args.chunk_size
        )

    _summarize_flags(f"TRAIN SAMPLE ({len(tr_foils):,} unique airfoils)", train_bundle["regime_flags"])
    _summarize_flags(f"VAL SAMPLE ({len(va_foils):,} unique airfoils)", val_bundle["regime_flags"])

    train_out = out_dir / "ibl_train_sample.npz"
    val_out = out_dir / "ibl_val_sample.npz"
    np.savez(train_out, **train_bundle)
    np.savez(val_out, **val_bundle)

    elapsed = time.perf_counter() - t0
    print(f"\n[+] Saved {train_out} ({train_out.stat().st_size / 1e6:.1f} MB)")
    print(f"[+] Saved {val_out} ({val_out.stat().st_size / 1e6:.1f} MB)")
    print(f"[+] Completed in {elapsed:.1f}s with 0 shared train/val geometries.")


if __name__ == "__main__":
    main()
