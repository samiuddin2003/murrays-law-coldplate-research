"""
Unstructured Boundary-Conforming Thermoelastic Stress FEA Solver
using Gmsh + scikit-fem (P2 Quadratic Triangular Elements).

Solves 2D variable-thickness plane-stress linear thermoelasticity for the brazed
Al 6061-T6 cold plate (thickness H_plate = 6.0 mm in solid ribs, t_skin = 3.0 mm
over internal coolant channels) with 4x clamped M6 corner mounting bolt holes:

  Weak form:
    integral_Omega t(x,y) * sigma(u) : eps(v) dOmega
        = integral_Omega t(x,y) * (C : eps_th(x,y)) : eps(v) dOmega
  where:
    eps_th(x,y) = alpha_s * (T_s(x,y) - T_ref) * I
    T_s(x,y) is bilinearly interpolated from the converged CFD solid temperature field.

Also computes:
  - Full von Mises stress field sigma_vM(x,y) [MPa]
  - Peak von Mises stress in the active channel/junction interior (excluding bolt-hole clamping singularities)
    as well as global peak von Mises stress
  - Yield safety factor SF = sigma_y / sigma_vM_max
  - Thermal displacement magnitude |u|_max [mm]
  - Low-cycle thermal fatigue life N_f via Al 6061-T6 Coffin-Manson-Basquin relation
"""

from typing import Dict, Optional, Tuple

import gmsh
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
from shapely.geometry import Polygon
import skfem
from skfem import Basis, BilinearForm, ElementTriP2, ElementVector, LinearForm, MeshTri, asm, condense, solve
from skfem.helpers import ddot, sym_grad, trace, eye

from src.cfd_solver import PROPS, MaterialProps
from src.geometry import SPEC


BOLT_CENTERS_M = [
    (0.007, 0.007),
    (SPEC.L * 1e-3 - 0.007, 0.007),
    (0.007, SPEC.W * 1e-3 - 0.007),
    (SPEC.L * 1e-3 - 0.007, SPEC.W * 1e-3 - 0.007),
]
BOLT_RADIUS_M = 0.0032  # M6 clearance hole radius = 3.2 mm


def _add_polygon_to_occ(poly: Polygon, scale: float = 1e-3) -> int:
    """Add a Shapely Polygon (exterior + interior holes) to Gmsh OCC kernel as a 2D surface."""
    p = poly.simplify(0.08, preserve_topology=True)

    def make_loop(coords):
        pts = [gmsh.model.occ.addPoint(x * scale, y * scale, 0.0) for x, y in coords[:-1]]
        lines = [gmsh.model.occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
        return gmsh.model.occ.addCurveLoop(lines)

    ext_loop = make_loop(list(p.exterior.coords))
    hole_loops = [make_loop(list(ring.coords)) for ring in p.interiors]
    surf = gmsh.model.occ.addPlaneSurface([ext_loop] + hole_loops)
    return surf


def build_plate_mesh(
    fluid_poly: Polygon,
    lc_global: float = 0.0032,
    lc_channel: float = 0.0014,
) -> Tuple[MeshTri, np.ndarray]:
    """
    Build a boundary-conforming unstructured triangular mesh of the cold plate
    with 4 M6 corner bolt holes removed and exact fluid-channel subdomain boundaries.

    Returns:
      mesh         : skfem.MeshTri
      is_channel_el: bool array of shape (nelems,) indicating channel-skin elements vs solid-rib elements
    """
    L_m = SPEC.L * 1e-3
    W_m = SPEC.W * 1e-3

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("coldplate_fea")

    try:
        # Outer plate rectangle
        plate_tag = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, L_m, W_m)

        # 4 corner M6 bolt holes
        bolt_tags = [(2, gmsh.model.occ.addDisk(bx, by, 0.0, BOLT_RADIUS_M, BOLT_RADIUS_M))
                     for bx, by in BOLT_CENTERS_M]
        plate_with_holes, _ = gmsh.model.occ.cut([(2, plate_tag)], bolt_tags, removeObject=True, removeTool=True)

        # Clip fluid polygon slightly inside plate edges (0.2 mm margin) so OCC fragment is clean
        fluid_surf = _add_polygon_to_occ(fluid_poly, scale=1e-3)

        # Fragment plate_with_holes by fluid_surf -> conforming internal boundaries!
        out_tags, _ = gmsh.model.occ.fragment(plate_with_holes, [(2, fluid_surf)])
        gmsh.model.occ.synchronize()

        # Keep only surfaces inside [0, L_m] x [0, W_m]
        surfs = gmsh.model.getEntities(2)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc_channel * 0.7)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc_global)

        # Refine near all internal channel curves
        curves = gmsh.model.getEntities(1)
        curve_tags = [c[1] for c in curves]
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", curve_tags)
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 100)

        f_thresh = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", lc_channel)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", lc_global)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", 0.0015)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMax", 0.0080)
        gmsh.model.mesh.field.setAsBackgroundMesh(f_thresh)

        gmsh.model.mesh.generate(2)

        # Extract nodes and triangles directly into scikit-fem MeshTri
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        node_map = {int(tag): idx for idx, tag in enumerate(node_tags)}
        pts = node_coords.reshape(-1, 3)[:, :2].T  # (2, n_nodes)

        elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(2)
        tris_list = []
        for etype, enodes in zip(elem_types, elem_node_tags):
            if etype == 2:  # 3-node triangle
                arr = np.array([node_map[int(t)] for t in enodes], dtype=np.int64).reshape(-1, 3)
                tris_list.append(arr)
        tris = np.vstack(tris_list).T  # (3, n_elems)
    finally:
        gmsh.finalize()

    mesh = MeshTri(pts, tris)

    # Classify each element centroid as channel_skin vs solid_rib using exact Shapely polygon
    cx_mm = np.mean(pts[0, tris], axis=0) * 1e3
    cy_mm = np.mean(pts[1, tris], axis=0) * 1e3
    from shapely import contains_xy
    is_channel_el = contains_xy(fluid_poly, cx_mm, cy_mm).astype(bool)

    return mesh, is_channel_el


def coffin_manson_life(sigma_vm_max_Pa: float, E: float = PROPS.E_s) -> float:
    """
    Estimate low-cycle/high-cycle thermal fatigue life (number of fast-charge cycles N_f)
    for Al 6061-T6 using the Coffin-Manson-Basquin strain-life equation under
    zero-to-peak (R=0) thermal cycling:
      eps_a = (sigma_f' / E) * (2*N_f)^b + eps_f' * (2*N_f)^c
    with Goodman mean-stress correction on the elastic term: sigma_f' -> sigma_f' - sigma_m.
    """
    sigma_amp = 0.5 * sigma_vm_max_Pa
    sigma_mean = 0.5 * sigma_vm_max_Pa
    eps_a = sigma_amp / E  # elastic-equivalent strain amplitude

    sigma_f_p = 610e6   # Pa (Al 6061-T6 fatigue strength coeff)
    b = -0.10
    eps_f_p = 0.25      # fatigue ductility coeff
    c = -0.60

    eff_sf = max(sigma_f_p - sigma_mean, 50e6)

    def f(log10_N):
        N2 = 2.0 * (10.0 ** log10_N)
        return (eff_sf / E) * (N2 ** b) + eps_f_p * (N2 ** c) - eps_a

    if f(2.0) <= 0.0:
        return 100.0
    if f(9.0) >= 0.0:
        return 1e9
    log_N = brentq(f, 2.0, 9.0)
    return float(10.0 ** log_N)


def solve_thermoelastic_fea(
    mesh: MeshTri,
    is_channel_el: np.ndarray,
    T_s_grid: np.ndarray,
    L_m: float,
    W_m: float,
    T_ref: float = 25.0,
    props: MaterialProps = PROPS,
) -> Dict[str, object]:
    """
    Solve 2D variable-thickness plane-stress linear thermoelasticity using P2 quadratic
    triangular elements in scikit-fem.
    """
    ny, nx = T_s_grid.shape
    xs = (np.arange(nx) + 0.5) * (L_m / nx)
    ys = (np.arange(ny) + 0.5) * (W_m / ny)
    T_interp = RegularGridInterpolator((ys, xs), T_s_grid, method="linear", bounds_error=False, fill_value=None)

    # Plane-stress Lame parameters:
    E = props.E_s
    nu = props.nu_s
    alpha = props.alpha_s
    mu_lame = E / (2.0 * (1.0 + nu))
    lam_ps = E * nu / (1.0 - nu ** 2)  # plane-stress effective lambda

    # Structural thickness field per element:
    # Solid ribs = 6.0 mm; channel skin (top + bottom walls) = 3.0 mm
    t_rib = SPEC.H_plate * 1e-3
    t_skin = (SPEC.t_top + SPEC.t_bot) * 1e-3
    t_elem = np.where(is_channel_el, t_skin, t_rib)  # shape (n_elems,)

    e_vec = ElementVector(ElementTriP2())
    basis = Basis(mesh, e_vec)

    # Precompute thickness & dT at quadrature points: shape (n_elems, n_qp)
    n_qp = basis.X.shape[1]
    t_qp = np.broadcast_to(t_elem[:, None], (mesh.nelements, n_qp))

    # basis.X has shape (2, n_elems, n_qp) -> note skfem uses (dim, nelems, nqp)
    qx = basis.global_coordinates()[0]  # (n_elems, n_qp)
    qy = basis.global_coordinates()[1]  # (n_elems, n_qp)
    pts_eval = np.stack([qy.ravel(), qx.ravel()], axis=-1)
    dT_qp = (T_interp(pts_eval).reshape(qx.shape) - T_ref)

    # Plane-stress constitutive operator: sigma = 2*mu*eps + lam_ps*tr(eps)*I
    @BilinearForm
    def stiffness(u, v, w):
        eu = sym_grad(u)
        ev = sym_grad(v)
        sigma_u = 2.0 * mu_lame * eu + lam_ps * eye(trace(eu), 2)
        return w.t * ddot(sigma_u, ev)

    # Thermal load vector: C : (alpha * dT * I) = (2*mu + 2*lam_ps) * alpha * dT * I = (E / (1 - nu)) * alpha * dT * I
    @LinearForm
    def thermal_load(v, w):
        ev = sym_grad(v)
        return w.t * (E / (1.0 - nu)) * alpha * w.dT * trace(ev)

    K = asm(stiffness, basis, t=t_qp)
    f = asm(thermal_load, basis, t=t_qp, dT=dT_qp)

    # Clamped Dirichlet BCs at the 4 M6 corner mounting bolt holes (u_x = u_y = 0)
    def bolt_dofs_filter(x):
        mask = np.zeros(x.shape[1], dtype=bool)
        for bx, by in BOLT_CENTERS_M:
            r = np.hypot(x[0] - bx, x[1] - by)
            mask |= (r <= BOLT_RADIUS_M + 1.5e-4)
        return mask

    D = basis.get_dofs(bolt_dofs_filter)
    u_sol = solve(*condense(K, f, D=D))

    # Post-process: evaluate displacement & von Mises stress at mesh vertices (P1 projection / direct evaluation)
    # Use P1 scalar basis for clean nodal plotting and element-averaged von Mises stress
    ux = u_sol[basis.nodal_dofs[0]]
    uy = u_sol[basis.nodal_dofs[1]]
    u_mag = np.hypot(ux, uy)

    # Evaluate exact thermoelastic stress at element quadrature points and average per element
    uh = basis.interpolate(u_sol)
    eps = sym_grad(uh)  # shape (2, 2, n_elems, n_qp)
    tr_eps = eps[0, 0] + eps[1, 1]
    th_term = (E / (1.0 - nu)) * alpha * dT_qp

    sxx = 2.0 * mu_lame * eps[0, 0] + lam_ps * tr_eps - th_term
    syy = 2.0 * mu_lame * eps[1, 1] + lam_ps * tr_eps - th_term
    sxy = 2.0 * mu_lame * eps[0, 1]

    svm_qp = np.sqrt(np.maximum(sxx ** 2 - sxx * syy + syy ** 2 + 3.0 * (sxy ** 2), 0.0))
    svm_elem = np.mean(svm_qp, axis=1)  # (n_elems,) in Pa

    # Element centroids
    cx = np.mean(mesh.p[0, mesh.t], axis=0)
    cy = np.mean(mesh.p[1, mesh.t], axis=0)

    # Active interior zone (exclude 12 mm radius around the 4 rigid bolt clamping circles
    # so we cleanly separate channel/junction thermal stress from bolt-hole bearing stress!)
    in_active = np.ones(mesh.nelements, dtype=bool)
    for bx, by in BOLT_CENTERS_M:
        in_active &= (np.hypot(cx - bx, cy - by) > 0.015)

    # Also evaluate stress specifically in the central bifurcation/channel-wall zone (x in [10, 190], y in [8, 112] mm)
    in_junction_zone = in_active & (cx >= 0.010) & (cx <= L_m - 0.010) & (cy >= 0.008) & (cy <= W_m - 0.008)

    svm_global_max_MPa = float(np.max(svm_elem) * 1e-6)
    svm_active_max_MPa = float(np.max(svm_elem[in_junction_zone]) * 1e-6)
    svm_active_p99_MPa = float(np.percentile(svm_elem[in_junction_zone], 99.0) * 1e-6)
    svm_mean_MPa = float(np.mean(svm_elem) * 1e-6)

    # Safety factor against Al 6061-T6 yield (276 MPa)
    sf_active = float((props.sigma_y * 1e-6) / max(svm_active_max_MPa, 1e-6))
    sf_global = float((props.sigma_y * 1e-6) / max(svm_global_max_MPa, 1e-6))
    nf_active = coffin_manson_life(svm_active_max_MPa * 1e6, E=E)

    return {
        "u_sol": u_sol,
        "u_mag_mm": u_mag * 1e3,
        "u_max_mm": float(np.max(u_mag) * 1e3),
        "svm_elem_MPa": svm_elem * 1e-6,
        "svm_global_max_MPa": svm_global_max_MPa,
        "svm_active_max_MPa": svm_active_max_MPa,
        "svm_active_p99_MPa": svm_active_p99_MPa,
        "svm_mean_MPa": svm_mean_MPa,
        "SF_active": sf_active,
        "SF_global": sf_global,
        "N_f_cycles": nf_active,
        "n_elems": int(mesh.nelements),
        "n_dofs": int(basis.N),
    }
