# SPDX-License-Identifier: GPL-3.0-or-later
#
import time
import os
import numpy as np

from topoptlab.fem import create_matrixinds
from topoptlab.elements.bilinear_quadrilateral import create_edofMat as create_edofMat2d
from topoptlab.elements.trilinear_hexahedron import create_edofMat as create_edofMat3d
from topoptlab.elements.linear_elasticity_2d import lk_linear_elast_2d
from topoptlab.elements.linear_elasticity_3d import lk_linear_elast_3d
from topoptlab.fem import assemble_matrix
from topoptlab.fem_solvers.bc_routines import apply_bc
from topoptlab.solve_linsystem import solve_lin

from femfrac.postprocessing import export_vtk, remove_rigid_body_motion
from femfrac.params import normalize_params, init_state
from bc import force_simple_shear_2d, force_pure_shear_2d, simple_shear_2d, pure_shear_2d, tensiletest_2d
from femfrac.fracture import burn_max_element, get_vm_stress, get_element_strain
from femfrac.disorder import weibull_redistribute

BC_2D = {
    "pure_shear_2d": pure_shear_2d,
    "simple_shear_2d": simple_shear_2d,
    "force_simple_shear_2d": force_simple_shear_2d,
    "force_pure_shear_2d": force_pure_shear_2d,
    "tensiletest_2d": tensiletest_2d,
}


def _resolve_bc(params):
    p = normalize_params(params)
    bc = p.get("bc", "pure_shear_2d")
    if callable(bc):
        return bc
    if p["ndim"] == 2:
        if bc in BC_2D:
            return BC_2D[bc]
        raise ValueError(f"Unknown 2D bc: {bc}")
    # 3D: try topoptlab tensiletest_3d as fallback
    if bc == "tensiletest_3d" or bc == "tensiletest":
        from topoptlab.example_bc.lin_elast import tensiletest_3d
        return tensiletest_3d
    raise ValueError(f"Unknown bc for ndim={p['ndim']}: {bc}")


def get_stiffnessmatrix(params, state=None):
    """Build FE matrices. Returns {"params","state"}."""
    p = normalize_params(params)
    st = init_state(p) if state is None else dict(state)

    nelx, nely, nelz = p["nelx"], p["nely"], p["nelz"]
    ndim = p["ndim"]
    xPhys = st.get("xPhys")
    if xPhys is None:
        xPhys = np.ones(np.prod(p["n"]).astype(int), dtype=float, order="F")
        st["xPhys"] = xPhys

    if ndim == 2:
        lk = lk_linear_elast_2d
        create_edofMat = create_edofMat2d
    else:
        lk = lk_linear_elast_3d
        create_edofMat = create_edofMat3d

    l = p["l"]
    Ke = lk(E=1.0, nu=p["nu"], l=l)
    nd_ndof = int(Ke.shape[0] / 2 ** ndim)
    ndof = int(np.prod(p["n"] + 1) * nd_ndof)
    edofMat, n1, n2, n3, n4 = create_edofMat(nelx=nelx, nely=nely, nelz=nelz, nnode_dof=nd_ndof)
    iK, jK = create_matrixinds(edofMat, mode=p["assembly_mode"])

    E_scaled = (p["Emin"] + (xPhys) ** p["penal"] * (p["Emax"] - p["Emin"]))
    if p["assembly_mode"] == "full":
        sK = (Ke.flatten()[:, None] * E_scaled).flatten(order="F")
    elif p["assembly_mode"] == "lower":
        assm_indcs = np.column_stack(np.tril_indices_from(Ke))
        assm_indcs = assm_indcs[np.lexsort((assm_indcs[:, 0], assm_indcs[:, 1]))]
        Kes = Ke[None, :, :] * E_scaled[:, None, None]
        sK = Kes[:, assm_indcs[:, 0], assm_indcs[:, 1]].reshape(np.prod(p["n"]) * int(Ke.shape[-1] / 2 * (Ke.shape[-1] + 1)))
    else:
        raise ValueError(f"Unknown assembly_mode: {p['assembly_mode']}")

    K = assemble_matrix(sK=sK, iK=iK, jK=jK, ndof=ndof, solver=p["lin_solver"], springs=None)

    p["Ke"] = Ke
    p["K_raw"] = K
    p["K"] = K
    p["edofMat"] = edofMat
    st["ndof"] = ndof
    st["nd_ndof"] = nd_ndof
    st["E_scaled"] = E_scaled
    st["xPhys"] = xPhys
    return {"params": p, "state": st}


def fem_tensiletest(params, state=None):
    """Run one FE simulation. Returns {"params","state"}."""
    p = normalize_params(params)
    st = init_state(p) if state is None else dict(state)

    # ensure matrices exist
    if p.get("K") is None or p.get("edofMat") is None or p.get("Ke") is None:
        out = get_stiffnessmatrix(p, st)
        p, st = out["params"], out["state"]

    bc_fn = _resolve_bc(p)
    ndof = st["ndof"]
    bc_out = bc_fn(p, st, ndof=ndof, sign=p.get("sign", 1), ymirror=p.get("ymirror", False))
    if isinstance(bc_out, dict):
        u, f, fixed, free = bc_out["u"], bc_out["f"], bc_out["fixed"], bc_out["free"]
    else:
        u, f, fixed, free = bc_out[0], bc_out[1], bc_out[2], bc_out[3]

    if st.get("f") is not None:
        f = st["f"]
    st["f"] = f
    st["u"] = u
    st["fixed"] = fixed
    st["free"] = free

    # material interpolation for yield
    thresholds = st.get("thresholds")
    if thresholds is None:
        thresholds = np.ones((np.prod(p["n"]).astype(int), 1))
        st["thresholds"] = thresholds
    yield_scaled = weibull_redistribute(thresholds, k=p["k"], scale=p["sigma_0"])
    st["yield_scaled"] = yield_scaled

    rhs = st["f"]
    K_raw = p.get("K_raw", p["K"])
    p["K"] = apply_bc(K=K_raw, solver=p["lin_solver"], free=free, fixed=fixed)
    u_sol, fact, precond = solve_lin(K=p["K"], rhs=rhs[free], solver=p["lin_solver"],
                                     preconditioner=p["preconditioner"])
    u[free, :] = u_sol
    st["fact"] = fact
    st["precond"] = precond

    u = remove_rigid_body_motion(u, p)["u"]
    st["u"] = u

    l = p["l"]
    if p["ndim"] == 2:
        sigma = st["f"].max() * (p["nely"] + 1) / l[1]
        print("sigma: ", sigma)
        print("eps_xx theory ", sigma / p["Emax"])
        print("eps_yy theory ", sigma / p["Emax"] * p["nu"])
        print("eps_xx measured ", np.abs(u[::2]).max() / (p["nelx"] * l[0]))
        print("eps_yy measured ", np.abs(u[1::2].max()) / (p["nely"] * l[1]))
    else:
        sigma = st["f"].max() * (p["nely"] + 1) * (p["nelz"] + 1) / (p["nely"] * p["nelz"] * l[1] * l[2])
        print("sigma: ", sigma)
        print("eps_xx theory ", sigma / p["Emax"])
        print("eps_yy theory ", sigma / p["Emax"] * p["nu"])
        print("eps_zz theory ", sigma / p["Emax"] * p["nu"])
        print("eps_xx measured ", np.abs(u[::3]).max() / (p["nelx"] * l[0]))
        print("eps_yy measured ", np.abs(u[1::3]).max() / (p["nely"] * l[1]))
        print("eps_zz measured ", np.abs(u[2::3]).max() / (p["nelz"] * l[2]))

    eps = np.array(get_element_strain(u, p, st, edofMat=p["edofMat"], l=l)["eps"])
    st["eps"] = eps
    st["eps_pl"] = np.zeros(st["eps"].shape, dtype=float)
    start = time.perf_counter()
    vm_out = get_vm_stress(eps, xPhys=(st.get("xPhys") if st.get("xPhys") is not None else p.get("xPhys")),
                           nelx=p["nelx"], nely=p["nely"], nelz=p.get("nelz"),
                           params=p)
    st["sigma_vm"] = vm_out["sigma_vm"]
    elapsed = time.perf_counter() - start
    print("elapsed time for calulating")
    # st["eps"] already set above; vm_out["eps"] is the filtered strain if needed

    fixed_or_not = np.zeros(st["f"].shape[0])
    fixed_or_not[fixed] = 1
    fixed_or_not_dict = {"fixed_x": fixed_or_not[::2, None], "fixed_y": fixed_or_not[1::2, None]}

    if p.get("export", True):
        export_vtk(p, st,
                   filename=p.get("file"),
                   xPhys=st.get("xPhys"),
                   u=st.get("u"), f=st.get("f"),
                   nodal_variables=fixed_or_not_dict,
                   element_variables={'yield': st.get("yield_scaled")},
                   eps=st.get("eps"),
                   eps_pl=st.get("eps_pl"),
                   stress_vm=st.get("sigma_vm"))

    return {"params": p, "state": st}


if __name__ == "__main__":
    import sys

    nelx = 64
    nely = 64
    nelz = None
    steps = 100
    if len(sys.argv) > 1:
        nelx = int(sys.argv[1])
    if len(sys.argv) > 2:
        nely = int(sys.argv[2])
    if len(sys.argv) > 3:
        nelz = int(sys.argv[3])

    params = normalize_params({
        "nelx": nelx, "nely": nely, "nelz": nelz,
        "l": 1.0,
        "Emax": 100, "Emin": 1e-9, "nu": 0.42,
        "penal": 3, "k": 4, "sigma_0": 2.7,
        "lin_solver": "cvxopt-cholmod", "preconditioner": None,
        "assembly_mode": "full",
        "bc": "tensiletest_2d",
        "sign": 1,
        "export": True,
        "steps": steps,
        "file": "dummy/dummy/dummy",
    })
    

    n = params["n"]
    thresholds = np.ones((np.prod(n).astype(int), 1))
    xPhys = np.ones((np.prod(n).astype(int), 1))
    xPhys = np.squeeze(xPhys, axis=1)
    damage = np.squeeze(np.zeros((np.prod(n).astype(int), 1)), axis=1)
    state = init_state(params, xPhys=xPhys, damage=damage, thresholds=thresholds)

    out = get_stiffnessmatrix(params, state)
    params, state = out["params"], out["state"]

    params["file"] =  "visualisation/{argbc}/{argbc}_{argk}_0".format(
                                    argbc = params["bc"], argk = params["k"])
    out = fem_tensiletest(params, state)
    params, state = out["params"], out["state"]

    out = burn_max_element(params, state)
    params, state = out["params"], out["state"]

    # re-apply BC to clean assembled matrix after burn/setup
    params["K"] = apply_bc(K=params.get("K_raw", params["K"]), solver=params["lin_solver"],
                           free=state["free"], fixed=state["fixed"])
    fact = None
    precond = None
    for step in range(1, params["steps"]):
        rhs = state["f"]
        u_sol, fact, precond = solve_lin(K=params["K"], rhs=rhs[state["free"]],
                                         solver=params["lin_solver"],
                                         preconditioner=params["preconditioner"],
                                         factorization=fact, P=precond)
        state["u"][state["free"], :] = u_sol
        state["fact"] = fact
        state["precond"] = precond
        eps = np.array(get_element_strain(state["u"], params, state, edofMat=params["edofMat"], l=params["l"])["eps"])
        state["eps"] = eps
        state["eps_pl"] = np.zeros(state["eps"].shape, dtype=float)
        start = time.perf_counter()
        vm_out = get_vm_stress(eps, xPhys=(state.get("xPhys") if state.get("xPhys") is not None else params.get("xPhys")),
                               nelx=params["nelx"], nely=params["nely"], nelz=params.get("nelz"),
                               params=params)
        state["sigma_vm"] = vm_out["sigma_vm"]
        elapsed = time.perf_counter() - start
        print(f'Took {elapsed:.6f} seconds \n')
        fixed_or_not = np.zeros(state["f"].shape[0])
        fixed_or_not[state["fixed"]] = 1
        fixed_or_not_dict = {"fixed_x": fixed_or_not[::2, None], "fixed_y": fixed_or_not[1::2, None]}
        if step % 100 == 0:
            params["file"] =  "visualisation/{argbc}/{argbc}_{argk}_{argstep}".format(
                                    argbc = params["bc"], argk = params["k"], argstep = step)
            export_vtk(params, state,
                       filename=params["file"],
                       xPhys=state["xPhys"] - state["damage"],
                       eps_pl=state["eps_pl"],
                       u=state["u"], f=state["f"], eps=state["eps"],
                       nodal_variables=fixed_or_not_dict,
                       element_variables={'yield': state["yield_scaled"]},
                       stress_vm=state["sigma_vm"])
        out = burn_max_element(params, state)
        params, state = out["params"], out["state"]
