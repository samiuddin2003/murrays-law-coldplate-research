"""
Verification & Validation (V&V) Suite for Coupled CFD + Thermoelastic FEA Solvers.

1. Analytical CFD Validation:
   Shah & London (1978) laminar rectangular duct Poiseuille number (f*Re) across aspect ratios.
2. Analytical FEA Validation:
   Fully constrained uniformly heated Al 6061-T6 plate exact plane-stress thermoelastic solution.
3. 3-Level Grid Independence Study & Roache's Grid Convergence Index (GCI):
   Evaluates dP, T_max, dT_max, and active-zone von Mises stress on Coarse/Medium/Fine meshes.
"""

import json
import os
import sys
import time
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from shapely.geometry import box
import skfem
from skfem import Basis, BilinearForm, ElementTriP2, ElementVector, LinearForm, MeshTri, asm, condense, solve
from skfem.helpers import ddot, eye, sym_grad, trace

from src.cfd_solver import (
    PROPS,
    make_heat_flux_field,
    rasterize_fluid_mask,
    solve_conjugate_heat_transfer,
    solve_navier_stokes_mac,
)
from src.fea_solver import build_plate_mesh, solve_thermoelastic_fea
from src.geometry import SPEC, get_all_designs


def shah_london_fRe(alpha_star: float) -> float:
    """Exact Shah & London (1978) Darcy friction factor * Re for laminar rectangular duct."""
    a = min(alpha_star, 1.0 / alpha_star)
    return 96.0 * (1.0 - 1.3553 * a + 1.9467 * a**2 - 1.7012 * a**3 + 0.9564 * a**4 - 0.2537 * a**5)


def validate_cfd_shah_london():
    """Validate depth-averaged NS solver against Shah-London laminar rectangular duct f*Re."""
    print("=== 1. CFD Validation: Shah-London Laminar Rectangular Duct ===")
    H_c = 3.0e-3
    L_m = 0.120
    results = []
    for w_mm in [6.0, 8.0, 12.0]:
        w_m = w_mm * 1e-3
        W_m = w_m  # domain is exactly the duct width
        nx, ny = 120, 40
        fluid_mask = np.ones((ny, nx), dtype=bool)
        D_h = 2.0 * w_m * H_c / (w_m + H_c)
        Re_target = 300.0
        u_mean = Re_target * PROPS.mu_f / (PROPS.rho_f * D_h)
        m_dot = PROPS.rho_f * u_mean * w_m * H_c

        flow = solve_navier_stokes_mac(fluid_mask, L_m, W_m, H_c, m_dot, max_iter=15, tol=1e-6)
        # Measure fully developed pressure gradient in second half of duct (x in [0.5L, 0.9L])
        i1, i2 = int(0.5 * nx), int(0.9 * nx)
        p_mean_1 = float(np.mean(flow["p"][:, i1]))
        p_mean_2 = float(np.mean(flow["p"][:, i2]))
        dp_dx = (p_mean_1 - p_mean_2) / ((i2 - i1) * (L_m / nx))

        # Darcy friction factor f = (dp/dx) * D_h / (0.5 * rho * u_mean^2)
        f_num = dp_dx * D_h / (0.5 * PROPS.rho_f * u_mean**2)
        fRe_num = f_num * Re_target
        alpha_star = H_c / w_m
        fRe_exact = shah_london_fRe(alpha_star)
        rel_err_pct = 100.0 * abs(fRe_num - fRe_exact) / fRe_exact
        print(
            f"  w={w_mm:4.1f} mm (alpha*={alpha_star:.3f}) | "
            f"f*Re_num={fRe_num:6.2f} vs Exact={fRe_exact:6.2f} | "
            f"err={rel_err_pct:.2f}% | mass_err={flow['mass_err']:.2e}"
        )
        results.append({
            "w_mm": w_mm,
            "alpha_star": alpha_star,
            "fRe_num": fRe_num,
            "fRe_exact": fRe_exact,
            "rel_err_pct": rel_err_pct,
            "mass_err": flow["mass_err"],
        })
    return results


def validate_fea_constrained_plate():
    """Validate scikit-fem P2 plane-stress thermoelasticity against exact biaxial solution."""
    print("\n=== 2. FEA Validation: Constrained Uniformly Heated Al 6061-T6 Plate ===")
    dT = 30.0  # K
    E = PROPS.E_s
    nu = PROPS.nu_s
    alpha = PROPS.alpha_s
    sigma_exact_MPa = (E * alpha * dT / (1.0 - nu)) * 1e-6  # 72.810 MPa

    mesh = MeshTri.init_tensor(np.linspace(0, 0.2, 21), np.linspace(0, 0.12, 13))
    e_vec = ElementVector(ElementTriP2())
    basis = Basis(mesh, e_vec)
    mu_l = E / (2.0 * (1.0 + nu))
    lam_ps = E * nu / (1.0 - nu**2)

    @BilinearForm
    def stiffness(u, v, w):
        eu, ev = sym_grad(u), sym_grad(v)
        return ddot(2.0 * mu_l * eu + lam_ps * eye(trace(eu), 2), ev)

    @LinearForm
    def load(v, w):
        return (E / (1.0 - nu)) * alpha * dT * trace(sym_grad(v))

    K = asm(stiffness, basis)
    f = asm(load, basis)
    D = basis.get_dofs()  # all outer boundary DOFs clamped
    u_sol = solve(*condense(K, f, D=D))

    uh = basis.interpolate(u_sol)
    eps = sym_grad(uh)
    tr_e = eps[0, 0] + eps[1, 1]
    th = (E / (1.0 - nu)) * alpha * dT
    sxx = 2.0 * mu_l * eps[0, 0] + lam_ps * tr_e - th
    syy = 2.0 * mu_l * eps[1, 1] + lam_ps * tr_e - th
    sxy = 2.0 * mu_l * eps[0, 1]
    svm = np.sqrt(np.maximum(sxx**2 - sxx * syy + syy**2 + 3.0 * sxy**2, 0.0)) * 1e-6
    svm_num_MPa = float(np.mean(svm))
    err_pct = 100.0 * abs(svm_num_MPa - sigma_exact_MPa) / sigma_exact_MPa
    print(f"  Exact sigma_vM = {sigma_exact_MPa:.4f} MPa | FEA = {svm_num_MPa:.4f} MPa | err = {err_pct:.6f}%")
    return {
        "dT_K": dT,
        "sigma_exact_MPa": sigma_exact_MPa,
        "sigma_fea_MPa": svm_num_MPa,
        "rel_err_pct": err_pct,
    }


def roache_gci(f1: float, f2: float, f3: float, r21: float, r32: float) -> Tuple[float, float]:
    """Compute Roache's Grid Convergence Index (GCI_fine %) using Fs=1.25."""
    eps32 = f3 - f2
    eps21 = f2 - f1
    if abs(eps21) < 1e-12 or abs(eps32) < 1e-12 or (eps32 * eps21 <= 0):
        # Monotonicity/tiny diff fallback: conservative 2nd-order estimate
        p = 2.0
    else:
        r = 0.5 * (r21 + r32)
        p = abs(np.log(abs(eps32 / eps21))) / np.log(r)
        p = float(np.clip(p, 0.5, 4.0))
    e21_a = abs((f1 - f2) / (abs(f1) + 1e-12))
    gci_fine_pct = 100.0 * 1.25 * e21_a / max(r21**p - 1.0, 0.1)
    return p, gci_fine_pct


def run_mesh_independence():
    """3-Level CFD & FEA Grid Independence Study on Design D (Murray-SR) at 4C (360 W, 0.030 kg/s)."""
    print("\n=== 3. 3-Level Grid Independence Study (Design D: Murray-SR, 4C, m_dot=0.030 kg/s) ===")
    designs = get_all_designs()
    poly = designs["murray_sr"]["fluid_poly"]
    L_m, W_m, H_c = SPEC.L * 1e-3, SPEC.W * 1e-3, SPEC.H_ch * 1e-3
    t_top, t_bot = SPEC.t_top * 1e-3, SPEC.t_bot * 1e-3
    w_rep = designs["murray_sr"]["widths_mm"][2] * 1e-3
    D_h = 2.0 * w_rep * H_c / (w_rep + H_c)

    cfd_levels = [
        ("Coarse", 125, 75, 0.0048, 0.0022),
        ("Medium", 175, 105, 0.0036, 0.0016),
        ("Fine",   240, 144, 0.0028, 0.0012),
    ]
    rows = []
    for name, nx, ny, lc_g, lc_c in cfd_levels:
        t0 = time.time()
        mask = rasterize_fluid_mask(poly, L_m, W_m, nx, ny)
        flow = solve_navier_stokes_mac(mask, L_m, W_m, H_c, m_dot=0.030, max_iter=20, tol=1e-5)
        q_flux = make_heat_flux_field(ny, nx, L_m, W_m, Q_total_W=360.0, hotspot=False)
        th = solve_conjugate_heat_transfer(mask, flow, L_m, W_m, H_c, t_top, t_bot, q_flux, D_h)
        mesh, is_ch = build_plate_mesh(poly, lc_global=lc_g, lc_channel=lc_c)
        fea = solve_thermoelastic_fea(mesh, is_ch, th["T_s"], L_m, W_m)
        dt = time.time() - t0
        rec = {
            "level": name,
            "cfd_nx": nx,
            "cfd_ny": ny,
            "cfd_cells": nx * ny,
            "dx_mm": SPEC.L / nx,
            "fea_elems": fea["n_elems"],
            "fea_dofs": fea["n_dofs"],
            "dP_Pa": flow["dP_Pa"],
            "T_max_C": th["T_max_C"],
            "dT_max_C": th["dT_max_C"],
            "svm_active_MPa": fea["svm_active_max_MPa"],
            "energy_err": th["energy_err"],
            "mass_err": flow["mass_err"],
            "time_s": dt,
        }
        rows.append(rec)
        print(
            f"  {name:6s} | CFD {nx}x{ny} ({nx*ny:5d}) | FEA {fea['n_elems']:5d} els | "
            f"dP={rec['dP_Pa']:7.1f} Pa | Tmax={rec['T_max_C']:.2f} C | "
            f"dT={rec['dT_max_C']:.2f} C | svm={rec['svm_active_MPa']:.2f} MPa | "
            f"E_err={rec['energy_err']:.2e} | {dt:.1f}s"
        )

    # GCI metrics (Fine=idx 2, Medium=idx 1, Coarse=idx 0)
    r21 = rows[1]["dx_mm"] / rows[2]["dx_mm"]
    r32 = rows[0]["dx_mm"] / rows[1]["dx_mm"]
    gci = {}
    for metric in ["dP_Pa", "T_max_C", "dT_max_C", "svm_active_MPa"]:
        p_ord, gci_pct = roache_gci(rows[2][metric], rows[1][metric], rows[0][metric], r21, r32)
        gci[metric] = {"order_p": p_ord, "GCI_fine_pct": gci_pct}
        print(f"  GCI_fine ({metric:15s}): {gci_pct:.3f}% (apparent order p={p_ord:.2f})")

    return {"levels": rows, "gci": gci}


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    out = {
        "cfd_shah_london": validate_cfd_shah_london(),
        "fea_constrained_plate": validate_fea_constrained_plate(),
        "mesh_independence": run_mesh_independence(),
    }
    with open("results/validation.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/validation.json")
