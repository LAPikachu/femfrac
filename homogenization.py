# SPDX-License-Identifier: GPL-3.0-or-later
#
import numpy as np
from scipy.linalg import solve
# set up finite element problem
from topoptlab.fem import create_matrixinds
from topoptlab.elements.bilinear_quadrilateral import create_edofMat as create_edofMat2d
from topoptlab.elements.bilinear_quadrilateral import apply_pbc as apply_pbc2d
from topoptlab.elements.trilinear_hexahedron import create_edofMat as create_edofMat3d
from topoptlab.elements.trilinear_hexahedron import apply_pbc as apply_pbc3d
# different elements/physics
from topoptlab.elements.linear_elasticity_2d import lk_linear_elast_2d,lf_strain_2d
from topoptlab.elements.linear_elasticity_3d import lk_linear_elast_3d, lf_strain_3d
# generic functions for solving phys. problem
from topoptlab.fem import assemble_matrix
from topoptlab.fem_solvers.bc_routines import apply_bc
from topoptlab.solve_linsystem import solve_lin
# boundary condition
from topoptlab.example_bc.lin_elast import singlenode
# output final design to a Paraview readable format
#from topoptlab.output_designs import export_vtk
from femfrac.postprocessing import export_vtk
from femfrac.fracture import (burn_max_element, get_vm_stress, weaken_structure,
                              insert_random_voids, get_element_strain, insert_hierarchical_gaps, insert_notch)
from femfrac.disorder import get_yield, weibull_redistribute
from femfrac.params import init_state, normalize_params
# MAIN DRIVER
def fem_homogenization(nelx, nely, nelz=None,
                       xPhys=None, penal=3,
                       Emax=1.0, Emin=1e-3, nu=1/3,
                       lin_solver="scipy-direct", preconditioner=None,
                       assembly_mode="full", l=1.,
                       file="homogenization",
                       export=False, debug=False):
    """
    Run a single finite element simulation on a regular grid performing linear
    homogenization along the lines of

    Andreassen, Erik, and Casper Schousboe Andreasen. "How to determine
    composite material properties using numerical homogenization."
    Computational Materials Science 83 (2014): 488-495.

    Parameters
    ----------
    nelx : int
        number of elements in x direction.
    nely : int
        number of elements in y direction.
    nelz : int or None
        number of elements in z direction. Only important if ndim is 3.
    xPhys : np.ndarray
        physical SIMP density
    penal : float
        penalty exponent for the SIMP method.
    Emax : float
        (maximum) Young's modulus. If xPhys is None, all elements take this
        value.
    Emin : float
        minimum Young's modulus for the modified SIMP approach.
    nu : float
        Poissson's ratio.
    solver : str
        solver for linear systems. Check function lin solve for available
        options.
    preconditioner : str or None
        preconditioner for linear systems.
    assembly_mode : str
        whether full or only lower triangle of linear system / matrix is
        created.
    l : float or tuple of length (ndim) or np.ndarray of shape (ndim)
        side lengths of domain.
    file : str
        name of output files
    export : bool
        if True, export design as vtk file.

    Returns
    -------
    None.

    """
    #
    if nelz is None:
        ndim = 2
    else:
        ndim = 3
    #
    if isinstance(l,float):
        l = np.array( [l for i in np.arange(ndim)])
    # calculate side lengths of elements
    el_sidelengths = l / np.array([nelx,nely,nelz][:ndim])
    # total number of design variables/elements
    if ndim == 2:
        n = nelx * nely
    elif ndim == 3:
        n = nelx * nely * nelz
    #
    if xPhys is None:
        xPhys = np.ones(n, dtype=float,order='F')
    # get element stiffness matrix, nodal forces and  element of freedom matrix
    if ndim == 2:
        Ke = lk_linear_elast_2d(E=1.0, nu=nu,
                                l=el_sidelengths)
        fe = []
        '''
        eps = np.eye(3)
        for i in range(int((ndim**2 + ndim) /2)):
            fe.append(lf_strain_2d(eps[i],E=1.0, nu=nu,l=el_sidelengths))
        '''
        # for one load case
        eps = np.array([1,0,0])
        fe.append(lf_strain_2d(eps,E=1.0, nu=nu,l=el_sidelengths))
        fe = np.column_stack(fe)
        # infer nodal degrees of freedom assuming that we have 4/8 nodes in 2/3
        nd_ndof = int(Ke.shape[0]/4)
        # element degree of freedom matrix plus some helper indices
        edofMat, n1, n2, n3, n4 = create_edofMat2d(nelx=nelx,nely=nely,
                                                   nnode_dof=nd_ndof)
        # apply pbc
        edofMat = apply_pbc2d(edofMat=edofMat, pbc=(True,True), nelx=nelx, nely=nely,
                              nnode_dof=nd_ndof)
    elif ndim == 3:
        Ke = lk_linear_elast_3d(E=1.0, nu=nu,l=el_sidelengths)
        fe = []
        eps = np.eye(6)
        for i in range(int((ndim**2 + ndim) /2)):
            fe.append(lf_strain_3d(eps[i],E=1.0, nu=nu,l=el_sidelengths))
        fe = np.column_stack(fe)
        # infer nodal degrees of freedom assuming that we have 4/8 nodes in 2/3
        nd_ndof = int(Ke.shape[0]/8)
        # element degree of freedom matrix plus some helper indices
        edofMat, n1, n2, n3, n4 = create_edofMat3d(nelx=nelx,nely=nely,
                                                   nelz=nelz,
                                                   nnode_dof=nd_ndof)
        # apply pbc
        edofMat = apply_pbc3d(edofMat=edofMat, pbc=(True,True,True),
                              nelx=nelx, nely=nely, nelz=nelz,
                              nnode_dof=nd_ndof)
    #
    ndof = edofMat.max()+1
    # find the imposed elemental field. Material properties are unimportant here
    # as it just depends on the geometry of the element, not its properties.
    if ndim == 2 and nd_ndof != 1:
        fixed = np.array([0,1,3])
    elif ndim == 3 and nd_ndof != 1:
        fixed = np.array([0,1,2,4,5,8])
    elif nd_ndof == 1:
        fixed = np.array([0])
    free = np.setdiff1d(np.arange(Ke.shape[-1]), fixed)
    u0 = np.zeros(fe.shape)
    u0[free] = solve(Ke[free,:][:,free],fe[free,:],
                     assume_a="sym")
    if debug:
        print("--- u0 ---")
        print(u0)
        print("--- Ke ---")
        print(Ke)
        print("--- fe ---")
        print(fe)
    # Construct the index pointers for the coo format
    iK,jK = create_matrixinds(edofMat,mode=assembly_mode)
    # BC's and support
    u,f,fixed,free,_ = singlenode(nelx=nelx,nely=nely,nelz=nelz,
                                  ndof=ndof)
    # interpolate material properties
    scale = (Emin+(xPhys)** penal*(Emax-Emin))
    Kes = Ke[None,:,:]*scale[:,None,None]
    fes = fe[None,:,:]*scale[:,None,None]
    # create entries of stiffness matrix
    if assembly_mode == "full":
        #sK = (KE.flatten()[:,None]*scale).flatten(order='F')
        sK = Kes.flatten()
    # assemble stiffness matrix
    KE = assemble_matrix(sK=sK,iK=iK,jK=jK,
                         ndof=ndof,solver=lin_solver,
                         springs=None) # works only for 2x2 (?!)
    # assemble forces
    np.add.at(f,
              edofMat,
              fes)
    # assemble completely
    rhs = f
    if debug:
        print("--- fixed ---")
        print(fixed)
        print("--- KE ---")
        print(KE)
        print("--- rhs ---")
        print(rhs)
    # apply boundary conditions to matrix
    KE = apply_bc(K=KE, solver=lin_solver,
                  free=free, fixed=fixed)
    # solve linear system. fact is a factorization and precond a preconditioner
    u[free, :], fact, precond, = solve_lin(K=KE, rhs=rhs[free],
                                           solver=lin_solver,
                                           preconditioner=preconditioner)
    if debug:
        print("--- u ---")
        print(u)
        print("--- f ---")
        print(f)
    # calculate effective elastic tensor
    CH = np.zeros((fe.shape[-1], fe.shape[-1]))
    cellVolume = np.prod(l)
    du = u0[None,:] - u[edofMat]
    for i in range(fe.shape[-1]):
        for j in range(fe.shape[-1]):
            # Homogenized elasticity tensor
            CH[i, j] = np.einsum('nj,nij,ni->n', du[:,:,i],Kes, du[:,:,j]).sum()
    CH = CH/cellVolume
    if debug:
        print('--- cellVolume ---')
        print(cellVolume)
    print('--- Homogenized elasticity tensor ---')
    print(CH)
    #
    if export:
        export_vtk(params={"nelx": nelx, "nely": nely, "nelz": nelz,
                           "file": file, "periodic": True,
                           "edofMat": edofMat},
                   filename=file,
                   xPhys=xPhys,
                   u=u, f=f,
                   elem_size=el_sidelengths)
    return u, f, KE, edofMat, ndof, nd_ndof, free, fixed, fact, precond

if __name__ == "__main__":
    #
    import sys
    nelx = 4
    nely = 4
    nelz = None
    if len(sys.argv)>1:
        nelx = int(sys.argv[1])
    if len(sys.argv)>2:
        nely = int(sys.argv[2])
    if len(sys.argv)>3:
        nelz = int(sys.argv[3])
    steps = 100
    penal=3 
    Emax=100 #GPa
    Emin=1e-9 #???
    nu=0.42 # e.g. Pt57.5Cu14.7- doi:10.1016/j.actamat.2007.01.052    
    l=1.
    sigma_0=2.7 #GPa
    solver = "cvxopt-cholmod"
    preconditioner=None
    p = normalize_params({
        "nelx": nelx, "nely": nely, "nelz": nelz,
        "l": l,
        "Emax": Emax, "Emin": Emin, "nu": nu,
        "penal": penal, "k": 4, "sigma_0": sigma_0,
        "lin_solver": solver, "preconditioner": preconditioner,
        "assembly_mode": "full",
        "bc": "tensiletest_2d",
        "sign": 1,
        "periodic": True,
        "export": True,
        "steps": steps,
    })
    #
    if nelz is None:
        #xPhys = np.random.rand(nelx*nely)
        xPhys = np.random.randint(0,2,(nelx,nely)).flatten()#np.eye(2).flatten()
        n = np.array([nelx,nely,nelz][:2])
    else:
        xPhys = np.random.rand(nelx*nely*nelz)
        n = np.array([nelx,nely,nelz][:3])
    thresholds = np.ones((np.prod(n).astype(int),1))#np.random.rand(np.prod(n).astype(int),1) *0.1 + 0.9
    damage = np.squeeze(np.zeros((np.prod(n).astype(int),1)), axis=1) 
    st = init_state(p, xPhys=xPhys, damage=damage, thresholds=thresholds)
    st["yield_scaled"] = weibull_redistribute(thresholds, k=p["k"], scale=p["sigma_0"])
    #
    u, f, KE, edofMat, ndof, nd_ndof, free, fixed, fact, precond =  fem_homogenization(nelx=nelx, nely=nely, nelz=nelz,
                       xPhys=xPhys,l=l, Emax=Emax, Emin=Emin, nu=nu,
                       penal=penal, lin_solver=p["lin_solver"],
                       preconditioner=p["preconditioner"],
                       assembly_mode=p["assembly_mode"])
    st["u"] = u
    st["f"] = f
    p["edofMat"] = edofMat
    p["ndof"] = ndof
    p["nd_ndof"] = nd_ndof
    p["K"] = KE
    st["fixed"] = fixed
    st["free"] = free
    st["fact"] = fact
    st["precond"] =precond

    eps = np.array(get_element_strain(u=u, params=p, state=st,
                                      edofMat=edofMat, l=l)["eps"])
    st["eps"] = eps
    eps_pl = np.zeros(eps.shape, dtype=float)
    st["eps_pl"] = eps_pl
    vm_out = get_vm_stress(st["eps"], xPhys=(st.get("xPhys") if st.get("xPhys") is not None else p.get("xPhys")),
                               nelx=p["nelx"], nely=p["nely"], nelz=p.get("nelz"),
                               params=p)
    st["sigma_vm"] = vm_out["sigma_vm"]
    fixed_or_not = np.zeros(st["f"].shape[0])
    fixed_or_not[st["fixed"]] = 1
    fixed_or_not_dict = {"fixed_x": fixed_or_not[::2, None], "fixed_y": fixed_or_not[1::2, None]}
    st["fact"] = None
    st["precond"] = None
    for step in range(1, p["steps"]):
        rhs = st["f"]
        u_sol, fact, precond = solve_lin(K=p["K"], rhs=rhs[st["free"]],
                                         solver=p["lin_solver"],
                                         preconditioner=p["preconditioner"],
                                         factorization=st["fact"], P=st["precond"])
        st["u"][st["free"], :] = u_sol
        st["fact"] = fact
        st["precond"] = precond
        eps = np.array(get_element_strain(st["u"], p, st, edofMat=p["edofMat"], l=p["l"])["eps"])
        st["eps"] = eps
        st["eps_pl"] = np.zeros(st["eps"].shape, dtype=float)
        vm_out = get_vm_stress(eps, xPhys=(st.get("xPhys") if st.get("xPhys") is not None else p.get("xPhys")),
                               nelx=p["nelx"], nely=p["nely"], nelz=p.get("nelz"),
                               params=p)
        st["sigma_vm"] = vm_out["sigma_vm"]
        fixed_or_not = np.zeros(st["f"].shape[0])
        fixed_or_not[st["fixed"]] = 1
        fixed_or_not_dict = {"fixed_x": fixed_or_not[::2, None], "fixed_y": fixed_or_not[1::2, None]}
        if step % 10 == 0:
            p["file"] =  "visualisation/{argbc}/{argbc}_{argk}_{argstep}".format(
                                    argbc = p["bc"], argk = p["k"], argstep = step)
            export_vtk(p, st,
                       filename=p["file"],
                       xPhys=st["xPhys"] - st["damage"],
                       eps_pl=st["eps_pl"],
                       u=st["u"], f=st["f"], eps=st["eps"],
                       nodal_variables=fixed_or_not_dict,
                       element_variables={'yield': st["yield_scaled"]},
                       stress_vm=st["sigma_vm"])
        out = burn_max_element(p, st)
        p, st = out["params"], out["state"]
