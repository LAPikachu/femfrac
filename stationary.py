# SPDX-License-Identifier: GPL-3.0-or-later
#
import numpy as np

from topoptlab.fem import create_matrixinds
from topoptlab.elements.bilinear_quadrilateral import create_edofMat as create_edofMat2d
from topoptlab.elements.trilinear_hexahedron import create_edofMat as create_edofMat3d
from topoptlab.example_bc.heat_conduction import rectangle_2d, heatplate_2d, heatplate_3d
from topoptlab.elements.poisson_2d import lk_poisson_2d
from topoptlab.elements.poisson_3d import lk_poisson_3d
from topoptlab.fem import assemble_matrix, apply_bc
from topoptlab.solve_linsystem import solve_lin
from topoptlab.material_interpolation import simp

from femfrac.postprocessing import export_vtk
from femfrac.params import normalize_params, init_state
from femfrac.fracture import burn_max_element, get_vm_stress, insert_random_voids, insert_hierarchical_gaps


def run_tensile_test(params, state=None):
    """Run a stationary heat-conduction FE simulation. Returns {"params","state"}."""
    p = normalize_params(params)
    st = init_state(p) if state is None else dict(state)

    nelx, nely, nelz = p["nelx"], p["nely"], p["nelz"]
    ndim = p["ndim"]
    if ndim == 2:
        lk = lk_poisson_2d
        create_edofMat = create_edofMat2d
        bc = heatplate_2d
    else:
        lk = lk_poisson_3d
        create_edofMat = create_edofMat3d
        bc = heatplate_3d

    xPhys = st.get("xPhys")
    if xPhys is None:
        xPhys = np.ones((np.prod(p["n"]).astype(int), 1), dtype=float, order="F")
        st["xPhys"] = xPhys

    l = p["l"]
    Ke = lk(k=1.0, l=l)
    nd_ndof = int(Ke.shape[0] / 2 ** ndim)
    ndof = int(np.prod(p["n"] + 1) * nd_ndof)
    edofMat, n1, n2, n3, n4 = create_edofMat(nelx=nelx, nely=nely, nelz=nelz, nnode_dof=nd_ndof)
    iK, jK = create_matrixinds(edofMat, mode=p.get("assembly_mode", "lower"))

    if p.get("assembly_mode", "lower") == "lower":
        assm_indcs = np.column_stack(np.tril_indices_from(Ke))
        assm_indcs = assm_indcs[np.lexsort((assm_indcs[:, 0], assm_indcs[:, 1]))]
    elif p.get("assembly_mode") == "full":
        assm_indcs = None
    else:
        raise ValueError("Unknown assembly_mode: " + str(p.get("assembly_mode")))

    bc_out = bc(nelx=nelx, nely=nely, nelz=nelz, ndof=ndof)
    # topoptlab bc may return tuple
    if isinstance(bc_out, dict):
        u, f, fixed, free = bc_out["u"], bc_out["f"], bc_out["fixed"], bc_out["free"]
    else:
        u, f, fixed, free, _ = bc_out

    kmax = p.get("kmax", p.get("Emax", 1.0))
    kmin = p.get("kmin", p.get("Emin", 1e-9))
    Kes = kmax * Ke[None, :, :] * simp(xPhys=xPhys, eps=kmin / kmax, penal=p["penal"])[:, :, None]
    if p.get("assembly_mode", "lower") == "full":
        sK = Kes.reshape(np.prod(Kes.shape))
    else:
        sK = Kes[:, assm_indcs[:, 0], assm_indcs[:, 1]].reshape(np.prod(p["n"]) * int(Ke.shape[-1] / 2 * (Ke.shape[-1] + 1)))

    K = assemble_matrix(sK=sK, iK=iK, jK=jK, ndof=ndof, solver=p["lin_solver"], springs=None)
    rhs = f
    p["K_raw"] = K
    K_bc = apply_bc(K=K, solver=p["lin_solver"], free=free, fixed=fixed)
    u[free, :], fact, precond = solve_lin(K=K_bc, rhs=rhs[free], solver=p["lin_solver"],
                                          preconditioner=p["preconditioner"])

    p["Ke"] = Ke
    p["K"] = K_bc
    p["edofMat"] = edofMat
    st.update({"u": u, "f": f, "free": free, "fixed": fixed, "ndof": ndof, "nd_ndof": nd_ndof,
               "fact": fact, "precond": precond, "xPhys": xPhys})

    eps = np.array(get_element_strain(st["u"], p, st, edofMat=p["edofMat"], l=p["l"])["eps"])
    xp = st["xPhys"] if st["xPhys"] is not None else p.get("xPhys")
    sigma_vm = get_vm_stress(eps, xPhys=xp, nelx=p["nelx"], nely=p["nely"], nelz=p.get("nelz"), params=p)["sigma_vm"]
    st["sigma_vm"] = sigma_vm

    if p.get("export", True):
        export_vtk(p, st, filename=p.get("file"), xPhys=xPhys, u=u, f=f, stress_vm=sigma_vm)

    return {"params": p, "state": st}


def make_xPhys_gradient(params, state):
    return {"params": normalize_params(params), "state": dict(state)}


def make_precrack(params, xPhys, xpos: int, length: int = 10, width: int = 2):
    p = normalize_params(params)
    nely = p["nely"]
    xPhys = np.asarray(xPhys).copy()
    for i in range(0, width):
        precrack_i = int(nely * xpos + nely * i)
        precrack_e = int(precrack_i + length)
        xPhys[precrack_i:precrack_e] = 0
    return {"xPhys": xPhys, "params": p}


if __name__ == "__main__":
    import sys
    nelx, nely, nelz = 4, 4, None
    steps = 1
    if len(sys.argv) > 1:
        nelx = int(sys.argv[1])
    if len(sys.argv) > 2:
        nely = int(sys.argv[2])
    if len(sys.argv) > 3:
        nelz = int(sys.argv[3])

    params = normalize_params({
        "nelx": nelx, "nely": nely, "nelz": nelz,
        "penal": 3, "Emax": 1.0, "Emin": 1e-9,
        "lin_solver": "cvxopt-cholmod", "preconditioner": None,
        "assembly_mode": "lower", "l": 1.0,
        "file": "stationary_heatconduction", "export": True, "steps": steps,
    })
    n = params["n"]
    thresholds = np.random.rand(np.prod(n).astype(int), 1) * 0.1 + 0.9
    xPhys = np.ones((np.prod(n).astype(int), 1))
    hg = insert_hierarchical_gaps(xPhys, params, 5, 0, 4)
    xPhys, heights = hg["xPhys"], hg["heights"]
    xPhys = insert_random_voids(xPhys, np.sum(heights), params)["xPhys"]
    state = init_state(params, xPhys=xPhys, thresholds=thresholds)

    params["file"] = "visualisation/hierarchical/tensile_test_0"
    out = run_tensile_test(params, state)
    params, state = out["params"], out["state"]
    out = burn_max_element(params, state)
    params, state = out["params"], out["state"]
    for step in range(1, params["steps"]):
        params["file"] = f"visualisation/hierarchical/tensile_test_{step}"
        out = run_tensile_test(params, state)
        params, state = out["params"], out["state"]
        out = burn_max_element(params, state)
        params, state = out["params"], out["state"]
