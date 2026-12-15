from typing import Union, Dict

import numpy as np
from meshio import Mesh

from femfrac.params import normalize_params


def get_rigid_body_modes(params: dict) -> dict:
    """
    Rigid body modes (translations and rotations) of a regular mesh.

    Returns dict with key "N" of shape (ndof, nmodes).
    """
    p = normalize_params(params)
    nelx, nely, nelz = p["nelx"], p["nely"], p["nelz"]
    if nelz is None:
        ndim = 2
        coords = [np.repeat(np.arange(nelx + 1), nely + 1).astype(float),
                  np.tile(np.arange(nely + 1), nelx + 1).astype(float)]
        coords[1] = nely - coords[1]
    else:
        ndim = 3
        coords = [np.tile(np.repeat(np.arange(nelx + 1), nely + 1),
                          nelz + 1).astype(float),
                  np.tile(np.arange(nely + 1), (nelx + 1) * (nelz + 1)).astype(float),
                  np.repeat(np.arange(nelz + 1), (nelx + 1) * (nely + 1)).astype(float)]
        coords[1] = nely - coords[1]
    nnode = coords[0].shape[0]
    centre = [0.5 * (c.min() + c.max()) for c in coords]
    modes = []
    for d in range(ndim):
        mode = np.zeros((nnode, ndim))
        mode[:, d] = 1.0
        modes.append(mode)
    if ndim == 2:
        mode = np.zeros((nnode, ndim))
        mode[:, 0] = -(coords[1] - centre[1])
        mode[:, 1] = (coords[0] - centre[0])
        modes.append(mode)
    else:
        mode = np.zeros((nnode, ndim))
        mode[:, 1] = -(coords[2] - centre[2])
        mode[:, 2] = (coords[1] - centre[1])
        modes.append(mode)
        mode = np.zeros((nnode, ndim))
        mode[:, 0] = (coords[2] - centre[2])
        mode[:, 2] = -(coords[0] - centre[0])
        modes.append(mode)
        mode = np.zeros((nnode, ndim))
        mode[:, 0] = -(coords[1] - centre[1])
        mode[:, 1] = (coords[0] - centre[0])
        modes.append(mode)
    N = np.stack(modes, axis=-1).reshape(nnode * ndim, len(modes))
    return {"N": N}


def remove_rigid_body_motion(u: np.ndarray, params: dict) -> dict:
    """Remove rigid body motion from a displacement field. Returns {"u": u}."""
    p = normalize_params(params)
    u = np.asarray(u, dtype=float)
    is_vector = (u.ndim == 1)
    uu = u.reshape(-1, 1) if is_vector else u
    N = get_rigid_body_modes(p)["N"]
    if uu.shape[0] != N.shape[0]:
        raise ValueError(
            f"u has {uu.shape[0]} dofs, but the mesh has {N.shape[0]} dofs.")
    coeffs, _, _, _ = np.linalg.lstsq(N, uu, rcond=None)
    uu = uu - N @ coeffs
    return {"u": uu.reshape(u.shape) if is_vector else uu}


def _get_threshold():
    try:
        from topoptlab.utils import threshold
        return threshold
    except Exception:
        def threshold(x, volfrac):
            x = np.asarray(x)
            flat = x.ravel()
            k = int(round((1.0 - volfrac) * flat.size))
            k = min(max(k, 0), flat.size - 1)
            t = np.partition(flat, k)[k]
            return (x >= t).astype(float)
        return threshold


def export_vtk(params: dict,
               state: Union[None, dict] = None,
               filename: Union[None, str] = None,
               xPhys: Union[None, np.ndarray] = None,
               nelz: Union[None, int] = None,
               x: Union[None, np.ndarray] = None,
               u: Union[None, np.ndarray] = None,
               f: Union[None, np.ndarray] = None,
               nodal_variables: Union[None, Dict] = None,
               element_variables: Union[None, Dict] = None,
               u_bw: Union[None, np.ndarray] = None,
               f_bw: Union[None, np.ndarray] = None,
               xTilde: Union[None, np.ndarray] = None,
               elem_size: Union[None, float, np.ndarray] = None,
               volfrac: Union[None, float] = None,
               stress_vm: Union[None, float, np.ndarray] = None,
               eps: Union[None, np.ndarray] = None,
               eps_pl: Union[None, np.ndarray] = None,
               vectors: Union[None, np.ndarray] = None) -> dict:
    """Export design to a vtk file. Returns dict with output info."""
    p = normalize_params(params)
    st = state or {}
    nelx, nely = p["nelx"], p["nely"]
    nelz = p["nelz"] if nelz is None else nelz
    filename = p.get("file", "visualisation/output") if filename is None else filename
    elem_size = p.get("l", 1.0) if elem_size is None else elem_size

    # fill from state if not explicitly provided
    if xPhys is None:
        xPhys = st.get("xPhys")
    if u is None:
        u = st.get("u")
    if f is None:
        f = st.get("f")
    if stress_vm is None:
        stress_vm = st.get("sigma_vm")
    if eps is None:
        eps = st.get("eps")
    if eps_pl is None:
        eps_pl = st.get("eps_pl")

    if nelz is None:
        _x, _y = np.meshgrid(np.linspace(0, nelx, nelx + 1),
                             np.linspace(nely, 0, nely + 1))
        points = np.column_stack((_x.flatten("F"),
                                  _y.flatten("F")))
    else:
        xcoords = np.linspace(0, nelx, nelx + 1)
        ycoords = np.linspace(nely, 0, nely + 1)
        zcoords = np.linspace(0, nelz, nelz + 1)
        _x = np.tile(np.repeat(xcoords, nely + 1), nelz + 1).flatten()
        _y = np.tile(ycoords, (nelx + 1) * (nelz + 1)).flatten()
        _z = np.repeat(zcoords, (nelx + 1) * (nely + 1))
        points = np.column_stack((_x, _y, _z))

    if elem_size is not None:
        ndim = points.shape[1]
        if isinstance(elem_size, (float, int)):
            elem_size_arr = np.full(ndim, float(elem_size), dtype=float)
        else:
            elem_size_arr = np.asarray(elem_size, dtype=float).ravel()
            if elem_size_arr.size == 1:
                elem_size_arr = np.full(ndim, float(elem_size_arr[0]), dtype=float)
        points = points * elem_size_arr[None, :]

    if nelz is None:
        elx, ely = np.arange(nelx)[:, None], np.arange(nely)[None, :]
        n1 = ((nely + 1) * elx + ely).flatten()
        n2 = ((nely + 1) * (elx + 1) + ely).flatten()
        idMat = np.column_stack((n1 + 1, n2 + 1, n2, n1))
    else:
        elx = np.arange(nelx)[None, :, None]
        ely = np.arange(nely)[None, None, :]
        elz_arr = np.arange(nelz)[:, None, None]
        n1 = ((nelx + 1) * (nely + 1) * elz_arr + (nely + 1) * elx + ely).flatten()
        n2 = ((nelx + 1) * (nely + 1) * elz_arr + (nely + 1) * (elx + 1) + ely).flatten()
        n3 = ((nelx + 1) * (nely + 1) * (elz_arr + 1) + (nely + 1) * elx + ely).flatten()
        n4 = ((nelx + 1) * (nely + 1) * (elz_arr + 1) + (nely + 1) * (elx + 1) + ely).flatten()
        idMat = np.column_stack((n1 + 1, n2 + 1, n2, n1,
                                 n3 + 1, n4 + 1, n4, n3))

    # Periodic data is stored on the reduced set of nodal degrees of freedom.
    # Expand it back to the full regular grid so that it can be written to VTK.
    if p.get("periodic", False):
        edofMat = p.get("edofMat")
        if edofMat is None:
            raise ValueError("Periodic export requires params['edofMat'].")
        edofMat = np.asarray(edofMat)
        if edofMat.shape[0] != idMat.shape[0] or \
                edofMat.shape[1] % idMat.shape[1] != 0:
            raise ValueError("params['edofMat'] does not match the mesh.")
        nd_ndof = edofMat.shape[1] // idMat.shape[1]
        full_edofMat = (nd_ndof * idMat[:, :, None] + \
                        np.arange(nd_ndof)[None, None, :]).reshape(
                            idMat.shape[0], -1)
        nnode = int(idMat.max()) + 1
        reduced_ndof = int(edofMat.max()) + 1
        # First degree of freedom of each element node in the periodic mesh.
        reduced_nodes = edofMat[:, ::nd_ndof] // nd_ndof
        # Zero-based node numbers of each element on the full mesh.
        full_nodes = idMat - 1

        def _expand(values: np.ndarray, full_inds: np.ndarray,
                    reduced_inds: np.ndarray, nfull: int) -> np.ndarray:
            squeeze = values.ndim == 1
            values = values[:, None] if squeeze else values
            full = np.zeros((nfull, values.shape[1]), dtype=values.dtype)
            full[full_inds.ravel()] = values[reduced_inds.ravel()]
            return full[:, 0] if squeeze else full

        def expand_periodic(field: np.ndarray, name: str) -> np.ndarray:
            field = np.asarray(field)
            if field.shape[0] == reduced_ndof:
                return _expand(field, full_edofMat, edofMat,
                               nnode * nd_ndof)
            if field.shape[0] == reduced_nodes.max() + 1:
                return _expand(field, full_nodes, reduced_nodes, nnode)
            raise ValueError(
                f"{name} has {field.shape[0]} entries but the periodic "
                f"mesh has {reduced_ndof} reduced dofs or "
                f"{reduced_nodes.max() + 1} reduced nodes.")

        if u is not None:
            u = expand_periodic(u, "u")
        if f is not None:
            f = expand_periodic(f, "f")
        if u_bw is not None:
            u_bw = expand_periodic(u_bw, "u_bw")
        if f_bw is not None:
            f_bw = expand_periodic(f_bw, "f_bw")
        if nodal_variables is not None:
            nodal_variables = {
                key: (None if value is None
                      else expand_periodic(value, key))
                for key, value in nodal_variables.items()
            }

    node_data = {}
    if u is not None:
        for i in np.arange(u.shape[1]):
            node_data.update({f"u{i}": u[:, i].reshape(points.shape[0],
                                                       int(u[:, i].shape[0] / points.shape[0]))})
    if u_bw is not None:
        for i in np.arange(u_bw.shape[1]):
            node_data.update({f"u_bw{i}": u_bw[:, i].reshape(points.shape[0],
                                                             int(u_bw[:, i].shape[0] / points.shape[0]))})
    if f is not None:
        for i in np.arange(f.shape[1]):
            node_data.update({f"f{i}": f[:, i].reshape(points.shape[0],
                                                       int(f[:, i].shape[0] / points.shape[0]))})
    if f_bw is not None:
        for i in np.arange(f_bw.shape[1]):
            node_data.update({f"f_bw{i}": f_bw[:, i].reshape(points.shape[0],
                                                             int(f_bw[:, i].shape[0] / points.shape[0]))})
    if nodal_variables is not None:
        for key in nodal_variables.keys():
            if nodal_variables[key] is None:
                continue
            for i in range(nodal_variables[key].shape[1]):
                node_data.update({f"{key}{i}": nodal_variables[key][:, i].reshape(points.shape[0],
                                                                                   int(nodal_variables[key][:, i].shape[0] / points.shape[0]))})

    el_data = {}
    if xPhys is not None:
        el_data.update({"xPhys": [xPhys]})
    if x is not None:
        el_data.update({"x": [x]})
    if xTilde is not None:
        el_data.update({"xTilde": [xTilde]})
    if volfrac is not None and xPhys is not None:
        threshold = _get_threshold()
        el_data.update({"xThresh": [threshold(xPhys, volfrac)]})
    if volfrac is not None and element_variables is not None and "xPhys" in element_variables.keys():
        threshold = _get_threshold()
        el_data.update({"xThresh": [threshold(element_variables["xPhys"], volfrac)]})
    if stress_vm is not None:
        el_data["stress_vm"] = [np.asarray(stress_vm, dtype=float)]
    if eps is not None:
        eps = np.asarray(eps, dtype=float)
        if eps.ndim == 1:
            el_data["eps"] = [eps]
        elif eps.ndim == 2 and eps.shape[1] == 4:
            eps_xx = eps[:, 0]
            eps_yy = eps[:, 3]
            eps_xy = 0.5 * (eps[:, 1] + eps[:, 2])
            eps_tensor = np.zeros((eps.shape[0], 9))
            eps_tensor[:, 0] = eps_xx
            eps_tensor[:, 1] = eps_xy
            eps_tensor[:, 3] = eps_xy
            eps_tensor[:, 4] = eps_yy
            el_data["eps_tensor"] = [eps_tensor]
        else:
            raise ValueError(f"eps must have shape (n_elem,) or (n_elem, 4), got {eps.shape}")
        if eps_pl is not None:
            eps_pl = np.asarray(eps_pl, dtype=float)
            if eps_pl.ndim == 1:
                el_data["eps_pl"] = [eps_pl]
            elif eps_pl.ndim == 2 and eps_pl.shape[1] == 4:
                eps_pl_xx = eps_pl[:, 0]
                eps_pl_yy = eps_pl[:, 3]
                eps_pl_xy = 0.5 * (eps_pl[:, 1] + eps_pl[:, 2])
                eps_pl_tensor = np.zeros((eps_pl.shape[0], 9))
                eps_pl_tensor[:, 0] = eps_pl_xx
                eps_pl_tensor[:, 1] = eps_pl_xy
                eps_pl_tensor[:, 3] = eps_pl_xy
                eps_pl_tensor[:, 4] = eps_pl_yy
                el_data["eps_pl_tensor"] = [eps_pl_tensor]
            else:
                raise ValueError(f"eps_pl must have shape (n_elem,) or (n_elem, 4), got {eps_pl.shape}")
    if vectors is not None:
        el_data["vectors"] = [np.asarray(vectors, dtype=float)]
    if element_variables is not None:
        for key in element_variables.keys():
            if element_variables[key] is None:
                continue
            if len(element_variables[key].shape) == 2:
                for i in range(element_variables[key].shape[1]):
                    el_data.update({f"{key}-{i}": [element_variables[key][:, i]]})
            elif len(element_variables[key].shape) == 1:
                if element_variables[key].dtype == np.int32:
                    element_variables[key] = element_variables[key].astype(np.int64)
                el_data.update({f"{key}": [element_variables[key]]})
            else:
                raise ValueError

    if nelz is None:
        Mesh(points,
             [("quad", idMat)],
             point_data=node_data,
             cell_data=el_data).write(filename + ".vtk")
    else:
        Mesh(points,
             [("hexahedron", idMat)],
             point_data=node_data,
             cell_data=el_data).write(filename + ".vtk")
    return {"filename": filename + ".vtk", "params": p, "state": st}
