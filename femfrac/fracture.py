import numpy as np
from topoptlab.elements.stress_measures import von_mises_stress
from topoptlab.elements.bilinear_quadrilateral import bmatrix_rectangle
from femfrac.disorder import get_yield, weibull_redistribute
from femfrac.params import normalize_params
from scipy.ndimage import gaussian_filter
from topoptlab.utils import map_eltoimg, map_imgtoel
from topoptlab.elements.trilinear_hexahedron import shape_functions_dxi as shape_functions_dxi_trilinear_hexahedron
from topoptlab.elements.trilinear_hexahedron import invjacobian_cuboid as invjacobian_cuboid_trilinear_hexahedron 
from topoptlab.elements.bilinear_quadrilateral import shape_functions_dxi as shape_functions_dxi_bilinear_quadrilateral 
from topoptlab.elements.bilinear_quadrilateral import invjacobian_rectangle as invjacobian_rectangle_bilinear_quadrilateral  

def get_x_coordinate(i, params):
    p = normalize_params(params)
    if p["nelz"] is None:
        return {"value": i // p["nelx"]}
    else:
        return {"value": None}


def get_y_coordinate(i, params):
    p = normalize_params(params)
    if p["nelz"] is None:
        return {"value": i % p["nelx"]}
    else:
        return {"value": None}


def ruler_sequence(levels: int) -> list[int]:
    if levels == 0:
        return [0]
    sub = ruler_sequence(levels - 1)
    return sub + [levels] + sub


def insert_hierarchical_gaps(xPhys, params, steps, delta_c, gap_width):
    p = normalize_params(params)
    nelx, nely, nelz = p["nelx"], p["nely"], p["nelz"]
    xPhys = np.asarray(xPhys).copy()
    if nelz is None:
        n = nelx * nely
        heights = np.array(ruler_sequence(steps))
        height_factor = (nely // 2) / max(heights)
        heights = heights * height_factor
        heights = np.asarray(heights, dtype="int")
        heights = np.repeat(heights, gap_width)
        middle_x = get_x_coordinate(n / 2, p)["value"]
        for i, c in enumerate(xPhys):
            x_coord = get_x_coordinate(i, p)["value"]
            y_coord = get_y_coordinate(i, p)["value"]
            if x_coord < heights[y_coord]:
                xPhys[i] = delta_c
        return {"xPhys": xPhys, "heights": heights, "params": p}
    else:
        raise NotImplementedError("Only 2D implemented")


def insert_notch(params, xPhys, length):
    p = normalize_params(params)
    nely = p["nely"]
    xPhys = np.asarray(xPhys).copy()
    middle = int(len(xPhys) // 2)
    xPhys[middle:int(middle + length)] = 0
    xPhys[middle - nely:int(middle + length - nely)] = 0
    return {"xPhys": xPhys, "params": p}


def insert_random_voids(xPhys, n, params):
    p = normalize_params(params)
    nelx, nely = p["nelx"], p["nely"]
    xPhys = np.asarray(xPhys).copy()
    index_array = np.arange(0, nelx * nely)
    index_array = index_array[index_array > nelx // 2 * nely]
    index_array = index_array[index_array % 2 == 0]
    index_array = index_array[index_array % 2 * nely < nely]
    index_array = index_array[index_array < (nelx - 1) * nely]
    index_array = index_array[index_array % nely != nely - 1]
    index_array = np.random.choice(index_array, size=n // 4)
    for i in index_array:
        xPhys[i] = 0
        xPhys[i + 1] = 0
        xPhys[i + nely] = 0
        xPhys[i + nely + 1] = 0
    return {"xPhys": xPhys, "params": p}


def get_D_planestress(E, nu):
    return {"D": E / (1 - nu ** 2) * np.array([[1., nu, 0.],
                                               [nu, 1., 0.],
                                               [0., 0., (1 - nu) / 2.]])}


def get_element_strain(u, params, state=None, edofMat=None, l=1.0):
    """
    Strain of every element of a 2d displacement field.
    Returns {"eps": np.ndarray shape (nelem,4)}.
    """
    p = normalize_params(params)
    st = state or {}
    edofMat = p.get("edofMat") if edofMat is None else edofMat
    if edofMat is None:
        edofMat = st.get("edofMat")
    nelz = p["nelz"]
    l = p.get("l", l)
    l = np.atleast_1d(np.asarray(l, dtype=float)).ravel()
    if nelz is None:
        if l.size == 1:
            l = np.repeat(l, 2)
        delta_N_e = shape_functions_dxi_bilinear_quadrilateral(0, 0)
        J_e_inv = invjacobian_rectangle_bilinear_quadrilateral(l[0], l[1])
        B_e = delta_N_e @ J_e_inv
    else:
        if l.size == 1:
            l = np.repeat(l, 3)
        delta_N_e = shape_functions_dxi_trilinear_hexahedron(0, 0, 0)
        J_e_inv = invjacobian_cuboid_trilinear_hexahedron(l[0], l[1], l[2])
        B_e = delta_N_e @ J_e_inv
    if edofMat.shape[1] == 8:
        ux = u[::2]
        uy = u[1::2]
        edofMatx = edofMat[:, ::2]
        edofMaty = edofMat[:, 1::2]
        eps_x = (ux[(edofMatx / 2).astype(int), 0][..., None] * B_e).sum(axis=1)
        eps_y = (uy[((edofMaty - 1) / 2).astype(int), 0][..., None] * B_e).sum(axis=1)
        eps = np.column_stack((eps_x, eps_y))
        return {"eps": eps}
    raise NotImplementedError("Only 2D 8-dof elements supported in get_element_strain")


def get_stress_tensor(eps, params=None, E=100, nu=0.42, index=None, mode_plain_strain=True):
    p = normalize_params(params) if params is not None else {}
    E = p.get("Emax", E)
    nu = p.get("nu", nu)
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    my = E / (2 * (1 + nu))
    c_11 = lam + 2 * my
    c_12 = lam
    c_66 = my
    if index is None:
        eps_1 = eps[:, 0]
        eps_2 = eps[:, 2]
        gamma_12 = eps[:, 1]
        sxx = c_11 * eps_1[..., None] + c_12 * eps_2[..., None]
        syy = c_12 * eps_1[..., None] + c_11 * eps_2[..., None]
        sxy = c_66 * gamma_12[..., None] / 2
        return {"stress": np.array([sxx, syy, sxy])}
    else:
        eps_1 = eps[0]
        eps_2 = eps[2]
        gamma_12 = eps[1]
        sxx = c_11 * eps_1[..., None] + c_12 * eps_2[..., None]
        syy = c_12 * eps_1[..., None] + c_11 * eps_2[..., None]
        sxy = c_66 * gamma_12[..., None] / 2
        return {"stress": np.array([sxx, syy, sxy])}


def get_flow_direction(eps, sigma_vm_loc, index):
    sxx, syy, sxy = get_stress_tensor(eps[index], index=index)["stress"]
    delta_eps_xx = (2 * sxx - syy) / (2 * sigma_vm_loc)
    delta_eps_yy = (2 * syy - sxx) / (2 * sigma_vm_loc)
    delta_eps_xy = 3 * sxy / sigma_vm_loc
    direction = np.array([delta_eps_xx, delta_eps_xy, delta_eps_yy, delta_eps_xy])
    return {"direction": direction}


def increment_eps_pl(eps, eps_pl, index, E_scaled, sigma_vm, shear_mod=30, de_0=0.005):
    flow_dir = get_flow_direction(eps, sigma_vm[index], index)["direction"].squeeze(-1)
    delta_eps_pl = de_0 * 2 * sigma_vm[index] / shear_mod
    increment = flow_dir * delta_eps_pl
    eps_pl = np.asarray(eps_pl).copy()
    eps_pl[index] += increment
    return {"eps_pl": eps_pl, "increment": increment}


def damage_element(index, params, state, t=1., relax=0.005):
    """
    Damage one element by adding an eigenstrain-equivalent nodal force.
    Returns {"params","state"}.
    """
    p = normalize_params(params)
    st = dict(state)
    eps = st["eps"]
    eps_pl = st["eps_pl"]
    sigma_vm = st["sigma_vm"]
    edofMat = p["edofMat"]
    l = p["l"]
    nu = p["nu"]
    eps_e = eps - eps_pl
    inc = increment_eps_pl(eps_e, eps_pl, index, st.get("E_scaled"), sigma_vm, shear_mod=nu, de_0=relax)
    st["eps_pl"] = inc["eps_pl"]
    delta_eps_pl = inc["increment"]
    l = np.asarray(p["l"], dtype=float).ravel()
    B_e = bmatrix_rectangle(xi=np.array([0.]), eta=np.array([0.]),
                            a=float(l[0]), b=float(l[1]))[0]
    eps_rearranged = np.array([delta_eps_pl[0], delta_eps_pl[2], delta_eps_pl[1]])
    df_eig = eps_rearranged @ B_e
    f_new = np.array(st["f"], copy=True)
    for e, i in enumerate(edofMat[index]):
        f_new[i] = df_eig[e]
    st["f"] = f_new
    return {"params": p, "state": st}


def burn_max_element(params, state, t=1., relax=0.0005):
    """
    Burn the element with maximum yield overshoot.
    Returns {"params","state"}.
    """
    p = normalize_params(params)
    st = dict(state)
    sigma_vm = np.array(st["sigma_vm"]).reshape(-1)
    yield_scaled = np.array(st["yield_scaled"]).reshape(-1)
    phi = sigma_vm - yield_scaled
    max_element_index = int(np.argmax(phi))
    damage = np.array(st["damage"], copy=True)
    damage[max_element_index] += relax
    st["damage"] = damage
    rescale = p["sigma_0"] * np.maximum(0.0, 1.0 + damage[max_element_index])
    yield_scaled[max_element_index] = weibull_redistribute(p["sigma_0"], scale=rescale)
    st["yield_scaled"] = yield_scaled
    out = damage_element(max_element_index, p, st, t=t, relax=relax)
    return {"params": out["params"], "state": out["state"]}


def gaussian_filter_eps(eps, params, sigma=3.0, mode="nearest"):
    p = normalize_params(params)
    nelx, nely = p["nelx"], p["nely"]
    eps = np.asarray(eps, dtype=float)
    img = map_eltoimg(eps, nelx=nelx, nely=nely)
    img = gaussian_filter(img, sigma=sigma, mode=mode, axes=(0, 1))
    return {"eps": map_imgtoel(img, nelx=nelx, nely=nely)}


def get_vm_stress(eps, xPhys, nelx, nely, nelz=None, params=None, sigma=3.0, mode="nearest"):
    """
    Compute von Mises stress from a precomputed element strain field.

    Parameters
    ----------
    eps : np.ndarray
        Element strain field of shape (nelx*nely, 4) (2D) unfiltered strain.
    xPhys : np.ndarray
        Physical densities for SIMP scaling, shape (nelem,1) or (nelem,).
    nelx, nely : int
        Number of elements in x/y direction.
    nelz : int or None
        Number of elements in z direction (3D). Only important if ndim is 3.
    params : dict or None, optional
        If provided, used by ``get_stress_tensor`` to read ``E`` and ``nu``
        (falls back to defaults 100 and 0.42). Typically the normalized
        simulation params dict.
    sigma : float, optional
        Gaussian standard deviation in element units for filtering. Default 3.0.
    mode : str, optional
        Boundary handling for ``gaussian_filter``. Default "nearest".

    Returns
    -------
    dict with keys "sigma_vm" and "eps" (filtered strain).
    """
    eps = np.asarray(eps, dtype=float)
    img = map_eltoimg(eps, nelx=nelx, nely=nely)
    img = gaussian_filter(img, sigma=sigma, mode=mode, axes=(0, 1))
    eps_filtered = map_imgtoel(img, nelx=nelx, nely=nely)
    stress = get_stress_tensor(eps_filtered, params)["stress"]
    sxx, syy, sxy = stress
    sigma_vm = von_mises_stress(np.squeeze([sxx, syy, sxy], axis=2).T, ndim=2)
    return {"sigma_vm": sigma_vm, "eps": eps_filtered}


def weaken_structure(index, xPhys):
    xPhys_new = np.array(xPhys, copy=True)
    xPhys_new[index] = 10e-9
    return {"xPhys": xPhys_new}


def increase_load(index, f, edofMat, load=1.):
    f_new = np.array(f, copy=True)
    indices = edofMat[index]
    f_new[indices] = load
    f_new[index] = load
    return {"f": f_new}


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    nx = 10
    ny = nx
    eps = np.zeros((nx * ny, 4))
    eps[55] = [1., 0, 0.5, 0]
    e_img = map_eltoimg(eps, nx, ny)
    gauss_eps = gaussian_filter_eps(eps, {"nelx": nx, "nely": ny, "nelz": None}, sigma=1)["eps"]
    gauss_img = map_eltoimg(gauss_eps, nx, ny)
    fig, ax = plt.subplots(2, 2)
    ax[0, 0].imshow(e_img[:, :, 0], vmin=0, vmax=1.0)
    ax[0, 1].imshow(e_img[:, :, 2], vmin=0, vmax=1.0)
    ax[1, 0].imshow(gauss_img[:, :, 0], vmin=0, vmax=1.0)
    ax[1, 1].imshow(gauss_img[:, :, 2], vmin=0, vmax=1.0)
    plt.show()
