import numpy as np

from femfrac.params import normalize_params


def _resolve_ndof(params, state=None, ndof=None):
    if ndof is not None:
        return int(ndof)
    if state is not None and state.get("ndof") is not None:
        return int(state["ndof"])
    p = normalize_params(params)
    nd_ndof = 2 if p["ndim"] == 2 else 3
    return int(np.prod(p["n"] + 1) * nd_ndof)


def rigid_body_dofs_2d(params):
    """
    Select three degrees of freedom whose constraint removes the rigid body
    modes (two translations and one rotation) of a regular 2d mesh.
    """
    p = normalize_params(params)
    nelx, nely = p["nelx"], p["nely"]
    ic, jc = nelx // 2, nely // 2
    n_center = ic * (nely + 1) + jc
    candidates = []
    for i, j in ((ic + 1, jc + 1), (ic - 1, jc - 1), (ic + 1, jc - 1), (ic - 1, jc + 1),
                 (ic, jc + 1), (ic, jc - 1)):
        if 0 <= i <= nelx and 0 <= j <= nely and j != jc:
            candidates.append((i, j))
    interior = [c for c in candidates
                if 1 <= c[0] <= nelx - 1 and 1 <= c[1] <= nely - 1]
    i, j = (interior + candidates)[0]
    return {"fixed": np.array([2 * n_center, 2 * n_center + 1, 2 * (i * (nely + 1) + j)], dtype=int)}


def sparse_rigid_body_dofs_2d(params):
    """
    Select three degrees of freedom whose constraint removes the rigid body
    modes (two translations and one rotation) of a regular 2d mesh, with the
    constrained nodes placed halfway between the centre and opposite corners.
    """
    p = normalize_params(params)
    nelx, nely = p["nelx"], p["nely"]
    iq1 = min(max(round(nelx / 4), 1), max(nelx - 1, 1))
    jq1 = min(max(round(nely / 4), 1), max(nely - 1, 1))
    iq2 = min(max(round(3 * nelx / 4), 1), max(nelx - 1, 1))
    jq2 = min(max(round(3 * nely / 4), 1), max(nely - 1, 1))

    pairs = (
        ((iq1, jq1), (iq2, jq2)),
        ((iq1, jq2), (iq2, jq1)),
        ((1, 1), (nelx - 1, nely - 1)),
        ((1, nely - 1), (nelx - 1, 1)),
        ((0, 0), (nelx, nely)),
        ((0, nely), (nelx, 0)),
    )
    for (i1, j1), (i2, j2) in pairs:
        valid = (0 <= i1 <= nelx and 0 <= j1 <= nely and
                 0 <= i2 <= nelx and 0 <= j2 <= nely)
        if valid and (i1, j1) != (i2, j2) and j1 != j2:
            break
    n1 = i1 * (nely + 1) + j1
    n2 = i2 * (nely + 1) + j2
    return {"fixed": np.array([2 * n1, 2 * n1 + 1, 2 * n2], dtype=int)}


def _bc_result(ndof, u, f, fixed):
    dofs = np.arange(ndof)
    return {
        "u": u,
        "f": f,
        "fixed": fixed,
        "free": np.setdiff1d(dofs, fixed),
        "springs": None,
    }


def force_simple_shear_2d(params, state=None, ndof=None, **kwargs):
    """Force-driven simple shear boundary conditions (2D)."""
    p = normalize_params(params)
    nelx, nely = p["nelx"], p["nely"]
    ndof = _resolve_ndof(p, state=state, ndof=ndof)
    if nely % 2 != 0:
        raise ValueError("This example works only for nely equal to an even number.")
    f = np.zeros((ndof, 1))
    u = np.zeros((ndof, 1))
    axis = kwargs.get("axis", "x")
    node = np.arange((nelx + 1) * (nely + 1))
    if axis == "x":
        stripe_index = node % (nely + 1)
    elif axis == "y":
        stripe_index = node // (nely + 1)
    else:
        raise ValueError("axis must be 'x' or 'y'.")
    stripe_sign = np.where(stripe_index % 2 == 0, 1.0, -1.0)
    f[0::2, 0] = stripe_sign
    fixed = sparse_rigid_body_dofs_2d(p)["fixed"]
    return _bc_result(ndof, u, f, fixed)


def simple_shear_2d(params, state=None, ndof=None, **kwargs):
    """Simple shear boundary conditions (2D)."""
    p = normalize_params(params)
    nely = p["nely"]
    ndof = _resolve_ndof(p, state=state, ndof=ndof)
    if nely % 2 != 0:
        raise ValueError("This example works only for nely equal to an even number.")
    f = np.zeros((ndof, 1))
    u = np.zeros((ndof, 1))
    f[-1:-(2 * (nely + 1)):-2] = 1.  # right side
    fixed = sparse_rigid_body_dofs_2d(p)["fixed"]
    fixed = np.unique(fixed)
    return _bc_result(ndof, u, f, fixed)


def force_pure_shear_2d(params, state=None, ndof=None, **kwargs):
    """Force-driven pure shear boundary conditions (2D)."""
    p = normalize_params(params)
    nelx, nely = p["nelx"], p["nely"]
    ndof = _resolve_ndof(p, state=state, ndof=ndof)
    if nely % 2 != 0:
        raise ValueError("This example works only for nely equal to an even number.")
    f = np.zeros((ndof, 1))
    u = np.zeros((ndof, 1))
    axis = kwargs.get("axis", "x")
    node = np.arange((nelx + 1) * (nely + 1))
    if axis == "x":
        stripe_index = node % (nely + 1)
    elif axis == "y":
        stripe_index = node // (nely + 1)
    else:
        raise ValueError("axis must be 'x' or 'y'.")
    stripe_sign = np.where(stripe_index % 2 == 0, 1.0, -1.0)
    f[0::2, 0] = stripe_sign
    f[1::2, 0] = stripe_sign
    fixed = sparse_rigid_body_dofs_2d(p)["fixed"]
    return _bc_result(ndof, u, f, fixed)


def pure_shear_2d(params, state=None, ndof=None, **kwargs):
    """Pure shear boundary conditions (2D)."""
    p = normalize_params(params)
    nelx, nely = p["nelx"], p["nely"]
    ndof = _resolve_ndof(p, state=state, ndof=ndof)
    sign = kwargs.get("sign", p.get("sign", 1))
    if nely % 2 != 0:
        raise ValueError("This example works only for nely equal to an even number.")
    f = np.zeros((ndof, 1))
    u = np.zeros((ndof, 1))
    f[1:(2 * (nely + 1)):2] = -1. * sign
    f[-1:-(2 * (nely + 1)):-2] = 1. * sign
    f[(nelx * 2)::(nelx + 1) * 2] = -1. * sign
    f[::(nelx + 1) * 2] = 1. * sign
    fixed = rigid_body_dofs_2d(p)["fixed"]
    return _bc_result(ndof, u, f, fixed)


def tensiletest_2d(params, state=None, ndof=None, **kwargs):
    """Tensile test boundary conditions (2D)."""
    p = normalize_params(params)
    nely = p["nely"]
    ndof = _resolve_ndof(p, state=state, ndof=ndof)
    sign = kwargs.get("sign", p.get("sign", 1))
    if nely % 2 != 0:
        raise ValueError("This example works only for nely equal to an even number.")
    f = np.zeros((ndof, 1))
    u = np.zeros((ndof, 1))
    f[-2:-(2 * (nely + 2)):-2] = 0.5 * sign
    f[:(2 * (nely + 2)):2] = -0.5 * sign
    fixed = sparse_rigid_body_dofs_2d(p)["fixed"]
    fixed = np.hstack(fixed)
    return _bc_result(ndof, u, f, fixed)
