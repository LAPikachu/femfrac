"""Helpers for simulation params/state dicts."""

from __future__ import annotations

from copy import deepcopy

import numpy as np


def normalize_params(params: dict) -> dict:
    """Return a normalized params dict with defaults and derived fields."""
    p = deepcopy(params)

    # mesh
    for key in ("nelx", "nely"):
        if key not in p:
            raise KeyError(f"Missing required param: {key}")
    p["nelx"] = int(p["nelx"])
    p["nely"] = int(p["nely"])
    p["nelz"] = None if p.get("nelz") is None else int(p["nelz"])
    p["ndim"] = 2 if p["nelz"] is None else 3
    p["n"] = np.array([p["nelx"], p["nely"], p["nelz"]][: p["ndim"]], dtype=int)

    l = p.get("l", 1.0)
    if isinstance(l, (float, int)):
        p["l"] = np.array([float(l)] * p["ndim"], dtype=float)
    else:
        l = np.asarray(l, dtype=float).ravel()
        if l.size == 1:
            l = np.repeat(l, p["ndim"])
        p["l"] = l.astype(float)

    # material / damage
    p.setdefault("Emax", 1.0)
    p.setdefault("Emin", 1e-9)
    p.setdefault("nu", 0.3)
    p.setdefault("penal", 3.0)
    p.setdefault("sigma_0", 1.0)
    p.setdefault("k", 4.0)

    # solver / assembly
    p.setdefault("lin_solver", "cvxopt-cholmod")
    p.setdefault("preconditioner", None)
    p.setdefault("assembly_mode", "full")

    # BC / load config
    p.setdefault("bc", "pure_shear_2d")
    p.setdefault("sign", 1)
    p.setdefault("ymirror", False)
    p.setdefault("periodic", False)

    # FE objects
    p.setdefault("Ke", None)
    p.setdefault("K", None)
    p.setdefault("K_raw", None)
    p.setdefault("edofMat", None)

    # export / run
    p.setdefault("file", "visualisation/output")
    p.setdefault("export", True)
    p.setdefault("steps", 1)

    return p


def init_state(params: dict, **overrides) -> dict:
    """Create a default state dict for the given params."""
    p = normalize_params(params)
    ndof_default = np.prod(p["n"] + 1) * (2 if p["ndim"] == 2 else 3)
    state = {
        "u": None,
        "f": None,
        "xPhys": None,
        "damage": None,
        "eps": None,
        "eps_pl": None,
        "sigma_vm": None,
        "yield_scaled": None,
        "E_scaled": None,
        "thresholds": None,
        "ndof": int(ndof_default),
        "nd_ndof": 2 if p["ndim"] == 2 else 3,
        "free": None,
        "fixed": None,
        "fact": None,
        "precond": None,
    }
    state.update(overrides)
    return state
