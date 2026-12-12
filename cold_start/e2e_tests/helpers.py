"""Shared opaque-box E2E test helpers, fail-loud lazy importers, AST anti-cheat
scanner, validators, and RAM-only Tier4SessionCache.

Never reads pre-saved eval_summary.json as a substitute for live evaluation.
Never skips missing product modules — always raises AssertionError (clean FAIL).
"""

from __future__ import annotations

import ast
import gc
import hashlib
import importlib
import inspect
import json
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Canonical paths & constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
COLD_START_DIR = REPO_ROOT / "cold_start"
RAW_OPERATOR_DIR = REPO_ROOT / "raw_operator"
MOTION_FAMILY_DIR = REPO_ROOT / "motion_family"
RUNS_DIR = REPO_ROOT / "runs"
EXPERIMENTS_MD = REPO_ROOT / "EXPERIMENTS.md"
BRAIN_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/"
    "jetski_remote_agents_3p_devbox/33fbc9b9-532a-4f47-9d06-9065bcb9472a"
)
MANIFEST_PATH = Path(__file__).resolve().parent / "protected_manifest.json"
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"

LEGACY_BRAIN_REPORTS: frozenset[str] = frozenset(
    {
        "phase1_cold_start_report.md",
        "phase1b_cold_start_report.md",
        "markov5_simulator_preview.md",
    }
)

FROZEN_TEST_ROOTS: frozenset[int] = frozenset({77003, 77004, 88003, 88004, 99003, 99004})
FROZEN_TEST_ROOT_NAMES: frozenset[str] = frozenset(
    {
        "TEST_THREEWAY_FIXED_ROOT",
        "TEST_THREEWAY_VARYJ_ROOT",
        "TEST_MARKOV03_FIXED_ROOT",
        "TEST_MARKOV03_VARYJ_ROOT",
        "TEST_MARKOV06_FIXED_ROOT",
        "TEST_MARKOV06_VARYJ_ROOT",
    }
)
PHASE1_TRAIN_ROOTS: frozenset[int] = frozenset({77001, 88001, 99001})
PHASE1_TRAIN_ROOT_NAMES: frozenset[str] = frozenset({"TRAIN_PHASE1C_ROOT"})

# Disjoint root reserved strictly for synthetic E2E tests
E2E_SYNTHETIC_ROOT = 220001

KEY_RAW_OPERATOR_DIGESTS: Dict[str, str] = {
    "raw_operator/core.py": "3b154f7c621c55b1818f89052f9498a30057f7151ac5f90bcdd392944e32bdb6",
    "raw_operator/sensor_scene.py": "765a93108b9afa1a2f88297e512532dfb1d0349a1ace11ff65eee5bca1febf0c",
    "raw_operator/threeway_scene.py": "6f0cfa184cc6f0d2e0e8706391c8de7844d8e39fcfd00f4e798ed9d47f125585",
    "raw_operator/tracklet_rms.py": "202a72594670dd7b1ad614f76a757a24e8254c8e25db8d586d5044909393a41c",
    "raw_operator/audit_rts.py": "713dc91b00c372174fce93c54a62ff602354228fe85a6b738c6c17ef1e881f49",
    "raw_operator/kalman.py": "ddcce025ab6c8021041566a73ba50fbf18ecbe9faae5b3c77763769cfbed8d01",
    "raw_operator/maneuver.py": "9a041f1b79b59e073eaea7726772959be227c2c4a66626197b0940af3d9ca031",
    "raw_operator/fit_evidence.py": "a7a17cb70e82a9c2e01293416f1e78ab670fdcced062be5dc8b31bc7d4282233",
    "raw_operator/iteration_paths.py": "8d4ed0e6b76dfb46fbbcc1df0036edab1e9c0bd80fe8f89ab0e8675f40d280d2",
    "raw_operator/audit_scored_iteration.py": "e9b2e14defc0dcd8858973603a3bf9f5d52e575c4ef67aa99dd14e95440c9b8e",
    "raw_operator/independent_plots.py": "773a625b1a09ffc81e3aec7827f09083e8addeb86f2dee206b39f641bd9ba296",
}

_BOOTSTRAPPED = False


def bootstrap_runtime() -> None:
    """Idempotently configure sys.path, single-threaded BLAS/Torch, and Agg backend."""
    global _BOOTSTRAPPED
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    for p in (str(REPO_ROOT), str(COLD_START_DIR), str(RAW_OPERATOR_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    if not _BOOTSTRAPPED:
        try:
            import torch

            try:
                torch.set_num_threads(1)
            except RuntimeError:
                pass
        except ImportError:
            pass
        try:
            import matplotlib

            matplotlib.use("Agg", force=False)
        except Exception:
            pass
        _BOOTSTRAPPED = True


def clean_subprocess_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MPLBACKEND"] = "Agg"
    return env


# ---------------------------------------------------------------------------
# Fail-loud progressive lazy importers (NEVER SkipTest, NEVER raw ImportError)
# ---------------------------------------------------------------------------
def require_module(name: str, feature: str) -> Any:
    """Lazily import a module; raise AssertionError (clean FAIL) if missing."""
    bootstrap_runtime()
    try:
        return importlib.import_module(name)
    except (ModuleNotFoundError, ImportError) as exc:
        raise AssertionError(
            f"[{feature} NOT IMPLEMENTED] Missing module '{name}': {exc}"
        ) from None


def require_attr(mod_or_name: Union[str, Any], attr: str, feature: str) -> Any:
    """Resolve an attribute on a module; raise AssertionError if missing."""
    mod = require_module(mod_or_name, feature) if isinstance(mod_or_name, str) else mod_or_name
    if not hasattr(mod, attr):
        raise AssertionError(
            f"[{feature} CONTRACT MISSING] '{mod.__name__}.{attr}' not found"
        )
    return getattr(mod, attr)


def require_file(path: Union[Path, str], feature: str, min_bytes: int = 1) -> Path:
    """Assert a file exists and meets min_bytes, else raise AssertionError."""
    p = Path(path)
    if not p.is_file():
        raise AssertionError(f"[{feature} MISSING] Required file not found: {p}")
    size = p.stat().st_size
    if size < min_bytes:
        raise AssertionError(
            f"[{feature} INVALID] File {p} too small ({size} B < {min_bytes} B)"
        )
    return p


def require_checkpoint(path: Union[Path, str], feature: str) -> Dict[str, Any]:
    """Load a PyTorch checkpoint and verify non-empty finite weights."""
    bootstrap_runtime()
    import torch

    p = require_file(path, feature, min_bytes=1024)
    try:
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
    except Exception:
        try:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise AssertionError(f"[{feature} INVALID CHECKPOINT] Failed to load {p}: {exc}") from None

    if not isinstance(ckpt, dict):
        raise AssertionError(
            f"[{feature} INVALID CHECKPOINT] Expected dict in {p}, got {type(ckpt).__name__}"
        )
    sd = ckpt.get("model", ckpt.get("state_dict"))
    if not isinstance(sd, dict) or len(sd) == 0:
        raise AssertionError(
            f"[{feature} INVALID CHECKPOINT] Missing or empty 'model'/'state_dict' in {p}"
        )
    for k, v in sd.items():
        if hasattr(v, "is_floating_point") and v.is_floating_point():
            if not torch.isfinite(v).all():
                raise AssertionError(
                    f"[{feature} INVALID CHECKPOINT] Non-finite tensor '{k}' in {p}"
                )
    return ckpt


# ---------------------------------------------------------------------------
# Zero-initialized residual activation helper (opaque-box)
# ---------------------------------------------------------------------------
def activate_zero_linear_layers(module: Any, seed: int = 123, std: float = 0.1) -> int:
    """Perturb zero-initialized nn.Linear weights/biases with a local RNG so
    residual branches are exercised during fresh-model invariance tests."""
    import torch
    import torch.nn as nn

    gen = torch.Generator().manual_seed(seed)
    count = 0
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, nn.Linear):
                if m.weight is not None and float(m.weight.abs().max().item()) == 0.0:
                    m.weight.copy_(torch.randn(m.weight.shape, generator=gen, dtype=m.weight.dtype) * std)
                    count += 1
                if m.bias is not None and float(m.bias.abs().max().item()) == 0.0:
                    m.bias.copy_(torch.randn(m.bias.shape, generator=gen, dtype=m.bias.dtype) * std)
                    count += 1
    return count


# ---------------------------------------------------------------------------
# Static AST Anti-Cheating & Zero-Leakage Scanner
# ---------------------------------------------------------------------------
_PHASE1_FORBIDDEN_SYMBOLS: frozenset[str] = frozenset(
    {
        "clutter_shift",
        "GLINT_SIGMA",
        "fit_evidence",
        "predictive_llr",
        "kalman",
        "robust_kf_evidence",
        "VehicleMotion",
        "MOTION",
        "MARKOV_EVAL_MOTION",
        "grid_states",
        "oracle_paths",
        "ScoredPass",
        "expm",
    }
)
_PHASE2_FORBIDDEN_SYMBOLS: frozenset[str] = frozenset(
    {
        "clutter_shift",
        "GLINT_SIGMA",
        "oracle_paths",
        "ScoredPass",
    }
)
_FORBIDDEN_INFO_KEYS: frozenset[str] = frozenset({"view", "clutter_kind", "clutter_shift"})


def _collect_docstring_node_ids(tree: ast.AST) -> Set[int]:
    ids: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    ids.add(id(val))
                    ids.add(id(node.body[0]))
    return ids


def scan_source_compliance(path: Union[Path, str], profile: str) -> List[str]:
    """AST-based static anti-cheating & zero-leakage scanner.

    Skips standalone docstrings and comments so documentation explaining
    'NO clutter_shift' never false-positives, while catching imports, names,
    attributes, subscript keys, .get(...) keys, and forbidden root constants.
    """
    p = Path(path)
    source = p.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(p))
    doc_ids = _collect_docstring_node_ids(tree)
    violations: List[str] = []

    if profile == "PHASE1_MODEL_FORBIDDEN":
        forbidden_syms = _PHASE1_FORBIDDEN_SYMBOLS
    elif profile == "PHASE2_MODEL_FORBIDDEN":
        forbidden_syms = _PHASE2_FORBIDDEN_SYMBOLS
    elif profile in ("TRAINER_NO_TEST_ROOTS", "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS"):
        forbidden_syms = frozenset({"clutter_shift", "GLINT_SIGMA"})
    elif profile == "NO_RAW_OPERATOR_MUTATION":
        forbidden_syms = frozenset()
    else:
        raise ValueError(f"Unknown scan profile: {profile!r}")

    for node in ast.walk(tree):
        if id(node) in doc_ids:
            continue

        # 1. Imports
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                for sym in parts + ([alias.asname] if alias.asname else []):
                    if sym in forbidden_syms:
                        violations.append(f"{p.name}:{node.lineno}: forbidden import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for part in mod.split("."):
                if part in forbidden_syms:
                    violations.append(f"{p.name}:{node.lineno}: forbidden import-from '{mod}'")
            for alias in node.names:
                if alias.name in forbidden_syms or (alias.asname and alias.asname in forbidden_syms):
                    violations.append(
                        f"{p.name}:{node.lineno}: forbidden imported symbol '{alias.name}' from '{mod}'"
                    )
                if profile in ("TRAINER_NO_TEST_ROOTS", "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS"):
                    if alias.name in FROZEN_TEST_ROOT_NAMES:
                        violations.append(
                            f"{p.name}:{node.lineno}: trainer imports frozen test root '{alias.name}'"
                        )
                if profile == "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS":
                    if alias.name in PHASE1_TRAIN_ROOT_NAMES:
                        violations.append(
                            f"{p.name}:{node.lineno}: Phase 2 trainer imports Phase 1 train root '{alias.name}'"
                        )

        # 2. Names and attributes
        if isinstance(node, ast.Name):
            if node.id in forbidden_syms:
                violations.append(f"{p.name}:{node.lineno}: forbidden symbol '{node.id}'")
            if profile in ("TRAINER_NO_TEST_ROOTS", "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS"):
                if node.id in FROZEN_TEST_ROOT_NAMES:
                    violations.append(f"{p.name}:{node.lineno}: trainer references '{node.id}'")
            if profile == "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS":
                if node.id in PHASE1_TRAIN_ROOT_NAMES:
                    violations.append(
                        f"{p.name}:{node.lineno}: Phase 2 trainer references '{node.id}'"
                    )
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden_syms:
                violations.append(f"{p.name}:{node.lineno}: forbidden attribute '.{node.attr}'")
            if profile in ("TRAINER_NO_TEST_ROOTS", "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS"):
                if node.attr in FROZEN_TEST_ROOT_NAMES:
                    violations.append(f"{p.name}:{node.lineno}: trainer references '.{node.attr}'")
            if profile == "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS":
                if node.attr in PHASE1_TRAIN_ROOT_NAMES:
                    violations.append(
                        f"{p.name}:{node.lineno}: Phase 2 trainer references '.{node.attr}'"
                    )

        # 3. Subscript access like info['view'], info['clutter_shift'], info['clutter_kind']
        if isinstance(node, ast.Subscript):
            slc = node.slice
            if isinstance(slc, ast.Constant) and isinstance(slc.value, str):
                key = slc.value
                if key in ("clutter_shift", "clutter_kind") and profile in (
                    "PHASE1_MODEL_FORBIDDEN",
                    "PHASE2_MODEL_FORBIDDEN",
                    "TRAINER_NO_TEST_ROOTS",
                    "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS",
                ):
                    violations.append(f"{p.name}:{node.lineno}: forbidden subscript key [{key!r}]")
                elif key == "view" and profile in ("PHASE1_MODEL_FORBIDDEN", "PHASE2_MODEL_FORBIDDEN"):
                    violations.append(f"{p.name}:{node.lineno}: forbidden subscript key ['view']")
                elif key == "view" and profile in (
                    "TRAINER_NO_TEST_ROOTS",
                    "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS",
                ):
                    # In Phase 1 trainers, info['view'] is allowed ONLY for within/cross-view auxiliary loss target
                    # construction (PROJECT.md), NEVER in Phase 2 trainer!
                    if profile == "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS":
                        violations.append(
                            f"{p.name}:{node.lineno}: Phase 2 trainer accesses info['view']"
                        )

        # 4. .get('clutter_shift') / .get('view') / baseline.pt literals
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "get" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    k = arg0.value
                    if k in ("clutter_shift", "clutter_kind") and profile in (
                        "PHASE1_MODEL_FORBIDDEN",
                        "PHASE2_MODEL_FORBIDDEN",
                        "TRAINER_NO_TEST_ROOTS",
                        "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS",
                    ):
                        violations.append(f"{p.name}:{node.lineno}: forbidden .get({k!r})")
                    elif k == "view" and profile in (
                        "PHASE1_MODEL_FORBIDDEN",
                        "PHASE2_MODEL_FORBIDDEN",
                        "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS",
                    ):
                        violations.append(f"{p.name}:{node.lineno}: forbidden .get('view')")

            # NO_RAW_OPERATOR_MUTATION check
            if profile == "NO_RAW_OPERATOR_MUTATION":
                call_src = ast.get_source_segment(source, node) or ""
                is_write = False
                if isinstance(node.func, ast.Name) and node.func.id == "open":
                    mode_val = None
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                        mode_val = str(node.args[1].value)
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                            mode_val = str(kw.value.value)
                    if mode_val and any(ch in mode_val for ch in ("w", "a", "x", "+")):
                        is_write = True
                elif isinstance(node.func, ast.Attribute) and node.func.attr in (
                    "write_text",
                    "write_bytes",
                    "unlink",
                    "rename",
                    "replace",
                ):
                    is_write = True
                if is_write and any(
                    tok in call_src for tok in ("raw_operator", "baseline.pt", "motion_family")
                ):
                    violations.append(
                        f"{p.name}:{node.lineno}: suspicious mutation of protected path: {call_src[:100]}"
                    )

        # 5. String literals mentioning baseline.pt in model modules
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if profile in ("PHASE1_MODEL_FORBIDDEN", "PHASE2_MODEL_FORBIDDEN"):
                if "baseline.pt" in node.value or "clutter_shift" in node.value:
                    violations.append(
                        f"{p.name}:{node.lineno}: forbidden string literal {node.value!r}"
                    )

        # 6. Integer constants for frozen test roots / Phase 1 train roots
        if isinstance(node, ast.Constant) and type(node.value) is int:
            if profile in ("TRAINER_NO_TEST_ROOTS", "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS"):
                if node.value in FROZEN_TEST_ROOTS:
                    violations.append(
                        f"{p.name}:{node.lineno}: trainer contains frozen test root literal {node.value}"
                    )
            if profile == "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS":
                if node.value in PHASE1_TRAIN_ROOTS:
                    violations.append(
                        f"{p.name}:{node.lineno}: Phase 2 trainer contains Phase 1 train root literal {node.value}"
                    )

    return violations


def assert_no_forbidden_params(fn: Any, forbidden: Set[str], label: str) -> None:
    sig = inspect.signature(fn)
    found = sorted(set(sig.parameters.keys()) & forbidden)
    if found:
        raise AssertionError(f"{label} signature contains forbidden parameter(s): {found}")


# ---------------------------------------------------------------------------
# Dynamic Perturbation, Symmetry & Contract Normalization Helpers
# ---------------------------------------------------------------------------
def flip_report_signs(reports: Sequence[Any], seed: int = 7) -> List[Any]:
    """Independently flip per-row signs (z_r, J_r) -> (-z_r, -J_r) for every report."""
    bootstrap_runtime()
    from core import Report

    rng = np.random.default_rng(seed)
    out = []
    for r in reports:
        m = len(r.z)
        signs = rng.choice([-1.0, 1.0], size=m)
        out.append(
            Report(
                time=float(r.time),
                z=(np.asarray(r.z, dtype=np.float64) * signs),
                J=(np.asarray(r.J, dtype=np.float64) * signs[:, None]),
            )
        )
    return out


def permute_reports(
    reports: Sequence[Any], seed: int = 19
) -> Tuple[List[Any], np.ndarray, np.ndarray]:
    """Randomly permute reports and return (permuted, perm, inv_perm)."""
    n = len(reports)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    inv_perm = np.argsort(perm)
    return [reports[int(i)] for i in perm], perm, inv_perm


def inject_equal_time_ties(
    reports: Sequence[Any],
    sigmas: Sequence[np.ndarray],
    n_ties: int = 6,
    seed: int = 31,
) -> Tuple[List[Any], List[np.ndarray]]:
    """Create a copy of (reports, sigmas) containing exact equal-time report ties."""
    bootstrap_runtime()
    from core import Report

    if len(reports) < 4:
        return list(reports), [np.asarray(s, dtype=np.float64).copy() for s in sigmas]
    rng = np.random.default_rng(seed)
    out_r = [
        Report(
            time=float(r.time),
            z=np.asarray(r.z, dtype=np.float64).copy(),
            J=np.asarray(r.J, dtype=np.float64).copy(),
        )
        for r in reports
    ]
    out_s = [np.asarray(s, dtype=np.float64).copy() for s in sigmas]
    # Snap up to n_ties interior reports to match a nearby report's exact timestamp
    idxs = rng.choice(np.arange(1, len(out_r) - 1), size=min(n_ties, len(out_r) - 2), replace=False)
    for idx in idxs:
        anchor = max(0, int(idx) - 1)
        out_r[int(idx)] = Report(
            time=float(out_r[anchor].time),
            z=out_r[int(idx)].z,
            J=out_r[int(idx)].J,
        )
    return out_r, out_s


def normalize_by_n(by_n: Dict[Any, Any], n: int) -> Optional[Dict[str, Any]]:
    """Lookup car-count entry supporting both string ('0'..'6') and int (0..6) keys."""
    if str(n) in by_n:
        return by_n[str(n)]
    if n in by_n:
        return by_n[n]
    return None


def parse_empty_clean(summary: Dict[str, Any]) -> Tuple[int, int]:
    """Return (empty_clean_int, empty_total_int) from eval_harness summary dict."""
    ec = summary.get("empty_clean")
    et = summary.get("empty_total")
    if isinstance(ec, str) and "/" in ec:
        a, b = ec.split("/", 1)
        return int(a), int(b)
    if ec is None or et is None:
        raise AssertionError(f"Summary missing empty_clean/empty_total: keys={sorted(summary.keys())}")
    return int(ec), int(et)


def unpack_v3_output(out: Any) -> Dict[str, Any]:
    """Normalize TraceSlotAssociatorV3 forward(..., return_aux=True) return value.

    Accepts any of the documented formats per PROJECT.md:128:
      - (logits, iter_logits, aux_dict)
      - (logits, aux_dict)
      - dict containing 'logits', 'h', 'prop_edges', etc.
    """
    import torch

    if isinstance(out, dict):
        logits = out["logits"]
        iter_logits = out.get("iter_logits")
        aux = out
    elif isinstance(out, tuple):
        if len(out) == 3:
            logits, iter_logits, aux = out
        elif len(out) == 2:
            logits, aux = out
            iter_logits = aux.get("iter_logits") if isinstance(aux, dict) else None
        else:
            raise AssertionError(f"Unexpected V3 tuple length {len(out)}; expected 2 or 3")
        if not isinstance(aux, dict):
            raise AssertionError(f"Expected aux to be dict, got {type(aux).__name__}")
    else:
        raise AssertionError(
            f"Unexpected V3 return type {type(out).__name__}; expected tuple or dict"
        )

    if not isinstance(logits, torch.Tensor):
        raise AssertionError(f"Expected logits Tensor, got {type(logits).__name__}")
    h = aux.get("h")
    prop_edges = aux.get("prop_edges")
    real_logits = aux.get("real_logits", aux.get("real_logit"))
    aff_within = aux.get("aff_within", aux.get("within_aff", aux.get("within_logits")))
    aff_cross = aux.get("aff_cross", aux.get("cross_aff", aux.get("cross_logits")))
    return {
        "logits": logits,
        "iter_logits": iter_logits,
        "aux": aux,
        "h": h,
        "prop_edges": prop_edges,
        "real_logits": real_logits,
        "aff_within": aff_within,
        "aff_cross": aff_cross,
    }


def extract_prop_edges(prop_edges: Any) -> Tuple[Any, Any, Any]:
    """Extract (edge_src, edge_dst, prop_weights) from dict or tuple/dataclass."""
    if isinstance(prop_edges, dict):
        src = prop_edges.get("edge_src", prop_edges.get("src"))
        dst = prop_edges.get("edge_dst", prop_edges.get("dst"))
        w = prop_edges.get("prop_weights", prop_edges.get("weights", prop_edges.get("alpha")))
        return src, dst, w
    if isinstance(prop_edges, (tuple, list)) and len(prop_edges) >= 3:
        return prop_edges[0], prop_edges[1], prop_edges[2]
    src = getattr(prop_edges, "edge_src", getattr(prop_edges, "src", None))
    dst = getattr(prop_edges, "edge_dst", getattr(prop_edges, "dst", None))
    w = getattr(prop_edges, "prop_weights", getattr(prop_edges, "weights", None))
    return src, dst, w


def discover_training_regimes(roots_mod: Any, root: int) -> List[Tuple[str, Any, int]]:
    """Opaque-box discovery of the 4 regime identifiers accepted by
    roots.sample_training_scene(root, step_idx, accum_idx, regime, n_cars).

    Returns list of 4 tuples: (canonical_tag, regime_arg, max_cars).
    """
    sample_fn = require_attr(roots_mod, "sample_training_scene", "F1")
    candidate_groups = [
        ("threeway_fixed", ["threeway_fixed", "threeway_fix", "3way_fix", "3w_fix", "threeway", 1], 3),
        ("markov5_fixed", ["markov5_fixed", "markov_fixed", "mk5_fix", "markov5", 2], 6),
        ("markov5_vary", ["markov5_varying_j", "markov5_vary", "markov_vary", "mk5_vary", "markov5_varyj", 3], 6),
        ("threeway_vary", ["threeway_varying_j", "threeway_vary", "3way_vary", "3w_vary", "threeway_varyj", 4], 3),
    ]
    # Also inspect public module-level constants if exposed (e.g. REGIMES, TRAIN_REGIMES)
    exported: List[Any] = []
    for attr_name in ("REGIMES", "TRAIN_REGIMES", "REGIME_DOMAINS", "REGIME_TO_DOMAIN"):
        val = getattr(roots_mod, attr_name, None)
        if isinstance(val, dict):
            exported.extend(list(val.keys()))
        elif isinstance(val, (list, tuple)):
            exported.extend(list(val))

    found: List[Tuple[str, Any, int]] = []
    used_args: Set[Any] = set()
    for tag, candidates, max_cars in candidate_groups:
        ordered = []
        for ex in exported:
            ex_l = str(ex).lower()
            is_mk = "markov" in ex_l or "mk" in ex_l
            is_tw = "three" in ex_l or "3w" in ex_l or "3way" in ex_l
            is_var = "var" in ex_l
            want_mk = "markov" in tag
            want_var = "vary" in tag
            if ((want_mk and is_mk) or (not want_mk and is_tw)) and (want_var == is_var):
                ordered.append(ex)
        ordered.extend(c for c in candidates if c not in ordered)
        matched = None
        for cand in ordered:
            if cand in used_args:
                continue
            try:
                res = sample_fn(root, 0, 0, cand, min(2, max_cars))
                if isinstance(res, tuple) and len(res) == 3:
                    matched = cand
                    break
            except Exception:
                continue
        if matched is None:
            raise AssertionError(
                f"[F1 CONTRACT] Could not find valid regime argument for '{tag}' in "
                f"roots.sample_training_scene (tried {ordered})"
            )
        used_args.add(matched)
        found.append((tag, matched, max_cars))
    return found


def discover_cli_flag(script_path: Union[Path, str], candidates: Sequence[str]) -> Optional[str]:
    """Query `script_path --help` and return the first matching flag from candidates."""
    p = Path(script_path)
    proc = subprocess.run(
        [str(VENV_PYTHON), str(p), "--help"],
        cwd=str(REPO_ROOT),
        env=clean_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    for flag in candidates:
        if re.search(rf"(?<!\S){re.escape(flag)}(?=[\s,=]|$)", help_text):
            return flag
    return None


# ---------------------------------------------------------------------------
# PNG, EXPERIMENTS.md, Brain Check-In & Protected Manifest Validators
# ---------------------------------------------------------------------------
def validate_png_file(
    path: Union[Path, str],
    *,
    min_width: int = 400,
    min_height: int = 200,
    min_bytes: int = 4096,
    min_std: float = 0.005,
) -> Dict[str, Any]:
    """Validate PNG magic bytes, IHDR/IEND, Pillow integrity, dimensions, and non-blank pixels."""
    from PIL import Image

    p = Path(path)
    if not p.is_file():
        raise AssertionError(f"PNG file does not exist: {p}")
    raw = p.read_bytes()
    if len(raw) < min_bytes:
        raise AssertionError(f"PNG file {p} too small: {len(raw)} B < {min_bytes} B")
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"Invalid PNG magic header in {p}")
    if raw[12:16] != b"IHDR":
        raise AssertionError(f"Missing IHDR chunk in {p}")
    if b"IEND" not in raw[-64:]:
        raise AssertionError(f"Missing IEND chunk near EOF in {p}")
    width, height = struct.unpack(">II", raw[16:24])
    if width < min_width or height < min_height:
        raise AssertionError(
            f"PNG {p} dimensions {width}x{height} below minimum {min_width}x{min_height}"
        )

    # Pillow structural verification
    with Image.open(p) as im:
        im.verify()
    with Image.open(p) as im2:
        rgb = np.asarray(im2.convert("RGB"), dtype=np.float32) / 255.0
    if not np.isfinite(rgb).all():
        raise AssertionError(f"Non-finite pixel values in {p}")
    pixel_std = float(rgb.std())
    if pixel_std <= min_std:
        raise AssertionError(
            f"PNG {p} appears blank/uniform (RGB std={pixel_std:.6f} <= {min_std})"
        )
    return {
        "path": str(p),
        "bytes": len(raw),
        "width": int(width),
        "height": int(height),
        "rgb_std": pixel_std,
    }


def parse_and_validate_experiments_md(
    path: Union[Path, str] = EXPERIMENTS_MD,
    *,
    require_final_milestones: bool = False,
) -> Dict[str, Any]:
    """Parse and validate append-only EXPERIMENTS.md structure and milestone tables."""
    p = require_file(path, "F3", min_bytes=200)
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise AssertionError(f"[F3 INVALID] {p} is not valid UTF-8: {exc}") from None

    headings = re.findall(r"^(#{1,3})\s+(.+)$", text, flags=re.MULTILINE)
    table_seps = re.findall(r"^\s*\|[\s:\-\|]+\|\s*$", text, flags=re.MULTILINE)
    if not headings:
        raise AssertionError(f"[F3 INVALID] {p} contains no Markdown headings")
    if not table_seps:
        raise AssertionError(f"[F3 INVALID] {p} contains no Markdown tables ('|---|')")

    for marker in ("<<<<<<<", "=======", ">>>>>>>"):
        if marker in text:
            raise AssertionError(f"[F9 INVALID] {p} contains unresolved conflict marker '{marker}'")

    low = text.lower()
    if require_final_milestones:
        if len(text.encode("utf-8")) < 500:
            raise AssertionError(f"[F3/S7] {p} too short for final campaign log ({len(text)} chars)")
        # Must record hypotheses/changes/ablations/results
        has_hyp = any(tok in low for tok in ("hypothesis", "hypotheses", "ablation", "change", "negative result"))
        if not has_hyp:
            raise AssertionError(
                f"[S7] {p} must document hypotheses, architecture/loss changes, or ablations"
            )
        # Must cover both Phase 1C (0-6) and Phase 2
        if not any(tok in low for tok in ("phase 1c", "phase1c", "model_v3", "v3")):
            raise AssertionError(f"[S7] {p} missing Phase 1C / V3 milestone section")
        if not any(tok in low for tok in ("phase 2", "phase2", "refiner", "closed-loop", "closed loop")):
            raise AssertionError(f"[S7] {p} missing Phase 2 closed-loop milestone section")
        # Must cover all 6 held-out regimes (either by root ID or explicit regime labels)
        regime_checks = [
            ("threeway fixed-J (77003)", ("77003", "threeway_fixed", "threeway fixed", "3w fix", "threeway (0–3) fix", "threeway 0-3 fix")),
            ("threeway varying-J (77004)", ("77004", "threeway_vary", "threeway vary", "3w vary")),
            ("markov5 0-3 fixed-J (88003)", ("88003", "markov5_0_3_fix", "markov5 0–3 fix", "markov5 0-3 fix", "mk5 0-3 fix")),
            ("markov5 0-3 varying-J (88004)", ("88004", "markov5_0_3_vary", "markov5 0–3 vary", "markov5 0-3 vary", "mk5 0-3 vary")),
            ("markov5 0-6 fixed-J (99003)", ("99003", "markov5_0_6_fix", "markov5 0–6 fix", "markov5 0-6 fix", "mk5 0-6 fix")),
            ("markov5 0-6 varying-J (99004)", ("99004", "markov5_0_6_vary", "markov5 0–6 vary", "markov5 0-6 vary", "mk5 0-6 vary")),
        ]
        missing_regimes = [
            label for label, tokens in regime_checks if not any(t in low for t in tokens)
        ]
        if missing_regimes:
            raise AssertionError(
                f"[S7] {p} missing held-out regime records: {missing_regimes}"
            )
        # Required RTS metric terminology
        metric_checks = [
            ("purity", ("purity", "pur")),
            ("coverage", ("cov", "coverage")),
            ("rms/oracle", ("rms", "oracle")),
            ("clutter FP", ("clutter", "fp")),
            ("empty scenes", ("empty",)),
        ]
        missing_metrics = [
            label for label, tokens in metric_checks if not any(t in low for t in tokens)
        ]
        if missing_metrics:
            raise AssertionError(
                f"[S7] {p} missing required RTS metric columns/records: {missing_metrics}"
            )
        # Reject placeholder rows in markdown tables
        for ln_no, line in enumerate(text.splitlines(), 1):
            if line.strip().startswith("|") and line.strip().endswith("|"):
                if re.search(r"\b(TODO|TBD)\b", line):
                    raise AssertionError(
                        f"[S7] {p}:{ln_no} contains unresolved placeholder in table: {line.strip()}"
                    )

    return {
        "path": str(p),
        "bytes": len(text.encode("utf-8")),
        "headings": [h[1] for h in headings],
        "table_count": len(table_seps),
    }


def validate_brain_checkin(
    brain_dir: Union[Path, str] = BRAIN_DIR,
    *,
    require_campaign_report: bool = True,
) -> Dict[str, Any]:
    """Validate fresh campaign check-in markdown artifact(s) and referenced PNGs."""
    bdir = Path(brain_dir)
    if not bdir.is_dir():
        raise AssertionError(f"[F3/S7 MISSING] Brain check-in directory does not exist: {bdir}")

    all_mds = sorted(bdir.glob("*.md"))
    campaign_mds = [p for p in all_mds if p.name not in LEGACY_BRAIN_REPORTS]

    if require_campaign_report and not campaign_mds:
        raise AssertionError(
            f"[F3/S7 MISSING] No new campaign check-in markdown artifact found in {bdir} "
            f"(only legacy reports present: {[p.name for p in all_mds]})"
        )

    img_pat = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
    validated_pngs: List[Dict[str, Any]] = []
    meas_pngs: List[str] = []
    tracks_pngs: List[str] = []
    broken_links: List[str] = []

    target_mds = campaign_mds if campaign_mds else all_mds
    for md in target_mds:
        text = md.read_text(encoding="utf-8")
        for raw_ref in img_pat.findall(text):
            ref = raw_ref.strip()
            if ref.startswith("file://"):
                ref = ref[len("file://") :]
            img_path = Path(ref) if Path(ref).is_absolute() else (bdir / ref)
            if not img_path.is_file():
                broken_links.append(f"{md.name} -> {raw_ref}")
                continue
            info = validate_png_file(img_path, min_width=400, min_height=200, min_bytes=4096)
            validated_pngs.append(info)
            if img_path.name.endswith("_measurements.png"):
                meas_pngs.append(str(img_path))
            if img_path.name.endswith("_tracks.png"):
                tracks_pngs.append(str(img_path))

    if broken_links:
        raise AssertionError(
            f"[F3/F9 INVALID] Broken image links in brain check-in artifacts: {broken_links}"
        )
    if require_campaign_report:
        if not meas_pngs:
            raise AssertionError(
                f"[S7 MISSING] Campaign brain check-in markdown ({[p.name for p in campaign_mds]}) "
                f"does not reference any valid *_measurements.png"
            )
        if not tracks_pngs:
            raise AssertionError(
                f"[S7 MISSING] Campaign brain check-in markdown ({[p.name for p in campaign_mds]}) "
                f"does not reference any valid *_tracks.png"
            )

    return {
        "campaign_reports": [str(p) for p in campaign_mds],
        "validated_pngs": validated_pngs,
        "measurements_pngs": meas_pngs,
        "tracks_pngs": tracks_pngs,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_protected_files(rel_target: str) -> List[Path]:
    target = REPO_ROOT / rel_target
    if target.is_file():
        return [target]
    if not target.is_dir():
        return []
    return sorted(
        (
            p
            for p in target.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        ),
        key=lambda p: p.relative_to(REPO_ROOT).as_posix(),
    )


def compute_dir_tree_hash(rel_dir: str) -> Tuple[int, str]:
    files = collect_protected_files(rel_dir)
    manifest_str = "".join(
        f"{sha256_file(p)}  {p.relative_to(REPO_ROOT).as_posix()}\n" for p in files
    )
    return len(files), hashlib.sha256(manifest_str.encode("utf-8")).hexdigest()


def verify_protected_files_intact(
    manifest_path: Union[Path, str] = MANIFEST_PATH,
) -> Dict[str, Any]:
    """Verify all 99 protected read-only files against protected_manifest.json."""
    mp = Path(manifest_path)
    if not mp.is_file():
        raise AssertionError(f"[F9 INFRA ERROR] Missing protected manifest: {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    expected_files: Dict[str, str] = manifest["files"]

    actual_paths: List[Path] = []
    for root_rel in manifest["protected_roots"]:
        actual_paths.extend(collect_protected_files(root_rel))
    actual_paths = sorted(actual_paths, key=lambda p: p.relative_to(REPO_ROOT).as_posix())
    actual_files = {p.relative_to(REPO_ROOT).as_posix(): sha256_file(p) for p in actual_paths}

    missing = sorted(set(expected_files.keys()) - set(actual_files.keys()))
    extra = sorted(set(actual_files.keys()) - set(expected_files.keys()))
    modified = sorted(
        k for k in set(expected_files.keys()) & set(actual_files.keys())
        if actual_files[k] != expected_files[k]
    )

    if missing or extra or modified:
        details = []
        if missing:
            details.append(f"missing({len(missing)}): {missing[:10]}")
        if extra:
            details.append(f"unexpected({len(extra)}): {extra[:10]}")
        if modified:
            details.append(f"modified({len(modified)}): {modified[:10]}")
        raise AssertionError(
            "[F9 READ-ONLY VIOLATION] Protected baseline files altered! " + "; ".join(details)
        )

    combined = hashlib.sha256(
        "\n".join(f"{k}:{v}" for k, v in sorted(actual_files.items())).encode("utf-8")
    ).hexdigest()
    pinned_combined = manifest["pinned_hashes"]["combined"]
    if combined != pinned_combined:
        raise AssertionError(
            f"[F9 READ-ONLY VIOLATION] Combined SHA-256 mismatch: {combined} != {pinned_combined}"
        )

    return {
        "total_files": len(actual_files),
        "combined_sha256": combined,
    }


# ---------------------------------------------------------------------------
# RAM-Only Live Inference Cache for Tier 4 (ZERO disk shortcuts, ZERO JSON reads)
# ---------------------------------------------------------------------------
REGIME_SPECS: Dict[str, Dict[str, Any]] = {
    "threeway_fixed": {
        "kind": "threeway",
        "root_const": "TEST_THREEWAY_FIXED_ROOT",
        "root": 77003,
        "count": 48,
        "varying_j": False,
        "max_cars": 3,
        "domain": 7,
        "batch": 0,
    },
    "threeway_vary": {
        "kind": "threeway",
        "root_const": "TEST_THREEWAY_VARYJ_ROOT",
        "root": 77004,
        "count": 24,
        "varying_j": True,
        "max_cars": 3,
        "domain": 7,
        "batch": 0,
    },
    "markov03_fixed": {
        "kind": "markov",
        "root_const": "TEST_MARKOV03_FIXED_ROOT",
        "root": 88003,
        "count": 48,
        "varying_j": False,
        "max_cars": 3,
        "domain": 7,
        "batch": 0,
    },
    "markov03_vary": {
        "kind": "markov",
        "root_const": "TEST_MARKOV03_VARYJ_ROOT",
        "root": 88004,
        "count": 24,
        "varying_j": True,
        "max_cars": 3,
        "domain": 7,
        "batch": 0,
    },
    "markov06_fixed": {
        "kind": "markov",
        "root_const": "TEST_MARKOV06_FIXED_ROOT",
        "root": 99003,
        "count": 56,
        "varying_j": False,
        "max_cars": 6,
        "domain": 7,
        "batch": 0,
    },
    "markov06_vary": {
        "kind": "markov",
        "root_const": "TEST_MARKOV06_VARYJ_ROOT",
        "root": 99004,
        "count": 28,
        "varying_j": True,
        "max_cars": 6,
        "domain": 7,
        "batch": 0,
    },
}


class Tier4SessionCache:
    """In-process RAM-only cache for live Tier 4 acceptance runs.

    NEVER caches predictions on disk and NEVER reads pre-saved eval_summary.json.
    """

    _models: Optional[Tuple[Any, Any, Dict[str, Any], Dict[str, Any]]] = None
    _banks: Dict[str, List[Any]] = {}
    _evals: Dict[Tuple[str, str, int, Optional[int]], Dict[str, Any]] = {}

    @classmethod
    def clear(cls) -> None:
        cls._models = None
        cls._banks.clear()
        cls._evals.clear()
        gc.collect()

    @classmethod
    def get_models(cls) -> Tuple[Any, Any, Dict[str, Any], Dict[str, Any]]:
        if cls._models is not None:
            return cls._models

        bootstrap_runtime()
        import torch

        load_p1 = require_attr("model_v3", "load_phase1_checkpoint", "F4")
        RefinerCls = require_attr("phase2_refiner", "ClosedLoopKFRefiner", "F7")

        p1_path = RUNS_DIR / "cold_start_phase1c" / "best.pt"
        p2_path = RUNS_DIR / "cold_start_phase2" / "best.pt"
        require_checkpoint(p1_path, "F5")
        p2_ckpt = require_checkpoint(p2_path, "F8")

        p1_model, p1_meta = load_p1(str(p1_path), device="cpu")
        p1_model.eval()
        if getattr(p1_model, "num_slots", None) != 12:
            raise AssertionError(
                f"[F5/T4] Expected Phase 1C model num_slots==12, got {getattr(p1_model, 'num_slots', None)}"
            )

        p2_cfg = p2_ckpt.get("config", {})
        if isinstance(p2_cfg, dict) and p2_cfg:
            sig = inspect.signature(RefinerCls.__init__)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            init_kwargs = (
                p2_cfg
                if accepts_var_kw
                else {k: v for k, v in p2_cfg.items() if k in sig.parameters}
            )
            p2_model = RefinerCls(**init_kwargs)
        else:
            p2_model = RefinerCls()
        sd = p2_ckpt.get("model", p2_ckpt.get("state_dict"))
        p2_model.load_state_dict(sd)
        p2_model.eval()

        for label, m in (("Phase 1C", p1_model), ("Phase 2", p2_model)):
            for name, param in m.named_parameters():
                if not torch.isfinite(param).all():
                    raise AssertionError(f"[T4] Non-finite parameter {name} in {label}")

        cls._models = (p1_model, p2_model, p1_meta, p2_ckpt)
        return cls._models

    @classmethod
    def get_verified_bank(cls, regime_key: str) -> List[Any]:
        if regime_key in cls._banks:
            return cls._banks[regime_key]

        bootstrap_runtime()
        spec = REGIME_SPECS[regime_key]
        roots = require_module("roots", "F1")
        from sensor_scene import draw

        root_val = require_attr(roots, spec["root_const"], "F1")
        if int(root_val) != spec["root"]:
            raise AssertionError(
                f"[F1] Root constant {spec['root_const']}={root_val}, expected {spec['root']}"
            )
        if spec["kind"] == "threeway":
            builder = require_attr(roots, "build_threeway_bank", "F1")
            bank = builder(
                root_val,
                spec["count"],
                varying_j=spec["varying_j"],
                domain=spec["domain"],
                batch=spec["batch"],
            )
        else:
            builder = require_attr(roots, "build_markov_bank", "F1")
            bank = builder(
                root_val,
                spec["count"],
                varying_j=spec["varying_j"],
                max_cars=spec["max_cars"],
                domain=spec["domain"],
                batch=spec["batch"],
            )

        expected_seeds = draw(spec["root"], spec["domain"], spec["batch"], spec["count"])
        actual_seeds = [int(item[0]) for item in bank]
        if actual_seeds != expected_seeds:
            raise AssertionError(
                f"[F1/T4] Bank '{regime_key}' seeds do NOT match raw_operator/sensor_scene.draw"
            )
        cls._banks[regime_key] = bank
        return bank

    @classmethod
    def eval_regime(
        cls,
        regime_key: str,
        *,
        mode: str = "phase2",
        n_passes: int = 3,
        max_scenes: Optional[int] = None,
    ) -> Dict[str, Any]:
        cache_key = (regime_key, mode, n_passes, max_scenes)
        if cache_key in cls._evals:
            return cls._evals[cache_key]

        bootstrap_runtime()
        import torch

        eval_harness = require_module("eval_harness", "F2")
        eval_bank_fn = require_attr(eval_harness, "evaluate_predictions_bank", "F2")
        run_pipeline = require_attr("phase2_refiner", "run_cold_start_pipeline", "F7")
        p1_model, p2_model, _, _ = cls.get_models()

        full_bank = cls.get_verified_bank(regime_key)
        bank = full_bank if max_scenes is None else full_bank[:max_scenes]

        per_scene_preds: Dict[int, np.ndarray] = {}
        t0 = time.perf_counter()

        def _predict_fn(data: Any, motion: Any) -> np.ndarray:
            reports, raw, _h, _labels, _src, _truth, sigmas, _info = data
            with torch.inference_mode():
                if mode == "phase1":
                    pred = np.asarray(p1_model.predict(raw), dtype=int)
                elif mode == "phase2":
                    out = run_pipeline(
                        p1_model, p2_model, reports, raw, sigmas, motion, n_passes=n_passes
                    )
                    pred = np.asarray(out["pred"], dtype=int)
                else:
                    raise ValueError(f"Unknown eval mode: {mode!r}")
            return pred

        # Wrap bank so we can record per-scene predictions cleanly while running eval_bank_fn
        # Check if full bank was already evaluated in same session when max_scenes is requested
        full_key = (regime_key, mode, n_passes, None)
        if max_scenes is not None and full_key in cls._evals:
            cached_preds = cls._evals[full_key]["_per_scene_preds"]
            idx_iter = iter(range(len(bank)))

            def _reuse_live_pred(data: Any, motion: Any) -> np.ndarray:
                idx = next(idx_iter)
                return cached_preds[idx]

            summary = eval_bank_fn(bank, _reuse_live_pred)
            result = dict(summary)
            result["n_scenes_executed"] = len(bank)
            result["live_inference_wall_s"] = max(
                1e-6, cls._evals[full_key]["live_inference_wall_s"] * (len(bank) / len(full_bank))
            )
            result["_per_scene_preds"] = {i: cached_preds[i] for i in range(len(bank))}
            cls._evals[cache_key] = result
            return result

        idx_counter = [0]

        def _recording_predict(data: Any, motion: Any) -> np.ndarray:
            pred = _predict_fn(data, motion)
            per_scene_preds[idx_counter[0]] = pred
            idx_counter[0] += 1
            return pred

        summary = eval_bank_fn(bank, _recording_predict)
        wall = time.perf_counter() - t0
        result = dict(summary)
        result["n_scenes_executed"] = len(bank)
        result["live_inference_wall_s"] = float(wall)
        result["_per_scene_preds"] = per_scene_preds
        cls._evals[cache_key] = result
        return result


__all__ = [
    "BRAIN_DIR",
    "COLD_START_DIR",
    "E2E_SYNTHETIC_ROOT",
    "EXPERIMENTS_MD",
    "FROZEN_TEST_ROOTS",
    "FROZEN_TEST_ROOT_NAMES",
    "KEY_RAW_OPERATOR_DIGESTS",
    "LEGACY_BRAIN_REPORTS",
    "MANIFEST_PATH",
    "MOTION_FAMILY_DIR",
    "RAW_OPERATOR_DIR",
    "REGIME_SPECS",
    "REPO_ROOT",
    "RUNS_DIR",
    "Tier4SessionCache",
    "VENV_PYTHON",
    "activate_zero_linear_layers",
    "assert_no_forbidden_params",
    "bootstrap_runtime",
    "clean_subprocess_env",
    "collect_protected_files",
    "compute_dir_tree_hash",
    "discover_cli_flag",
    "discover_training_regimes",
    "extract_prop_edges",
    "flip_report_signs",
    "inject_equal_time_ties",
    "normalize_by_n",
    "parse_and_validate_experiments_md",
    "parse_empty_clean",
    "permute_reports",
    "require_attr",
    "require_checkpoint",
    "require_file",
    "require_module",
    "scan_source_compliance",
    "sha256_file",
    "unpack_v3_output",
    "validate_brain_checkin",
    "validate_png_file",
    "verify_protected_files_intact",
]
