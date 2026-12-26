"""
Master Coupled CFD + Thermoelastic Stress FEA Parametric Study Runner (Parallelized).

Executes 40 coupled simulations across:
  - 4 area-matched cold plate topologies (parallel, serpentine, murray, murray_sr)
  - 3 coolant mass flow rates: m_dot in {0.015, 0.030, 0.045} kg/s
  - 3 uniform fast-charging heat loads: 2C (120 W), 4C (360 W), 6C (720 W)
  - 1 non-uniform localized hotspot case: 4C_hotspot (360 W total, 2.5x local peak) at 0.030 kg/s

Runs all 4 designs concurrently across 4 CPU cores and saves:
  - results/parametric_results.csv  : Full quantitative table for all 40 runs
  - results/fields_<design>_4C.npz  : High-res CFD + FEA fields at 4C, 0.030 kg/s
  - results/fields_<design>_6C.npz  : High-res CFD + FEA fields at 6C, 0.030 kg/s
  - results/fields_<design>_4C_hotspot.npz : Hotspot case fields at 0.030 kg/s
"""

from concurrent.futures import ProcessPoolExecutor
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.cfd_solver import (
    PROPS,
    make_heat_flux_field,
    rasterize_fluid_mask,
    solve_conjugate_heat_transfer,
    solve_navier_stokes_mac,
)
from src.fea_solver import build_plate_mesh, solve_thermoelastic_fea
from src.geometry import SPEC, get_all_designs


# Fine mesh parameters (verified via 3-level GCI study)
CFD_NX = 240
CFD_NY = 144
FEA_LC_GLOBAL = 0.0030
FEA_LC_CHANNEL = 0.0013

FLOW_RATES = [0.015, 0.030, 0.045]  # kg/s
HEAT_CASES = [
    ("2C", 120.0, False),
    ("4C", 360.0, False),
    ("6C", 720.0, False),
]


def representative_Dh(design_key: str, design_info: dict, H_c: float) -> float:
    """Characteristic hydraulic diameter of main cooling channels [m]."""
    if design_key in ("murray", "murray_sr"):
        w_rep = float(np.mean(design_info["widths_mm"][1:])) * 1e-3
    else:
        w_rep = design_info["param_mm"] * 1e-3
    return 2.0 * w_rep * H_c / (w_rep + H_c)


def run_single_design(dkey: str):
    """Run all 10 coupled CFD+FEA cases for one cold plate design."""
    designs = get_all_designs()
    dinfo = designs[dkey]
    L_m = SPEC.L * 1e-3
    W_m = SPEC.W * 1e-3
    H_c = SPEC.H_ch * 1e-3
    t_top = SPEC.t_top * 1e-3
    t_bot = SPEC.t_bot * 1e-3

    t0 = time.time()
    poly = dinfo["fluid_poly"]
    D_h = representative_Dh(dkey, dinfo, H_c)
    fluid_mask = rasterize_fluid_mask(poly, L_m, W_m, CFD_NX, CFD_NY)

    mesh, is_ch_el = build_plate_mesh(poly, lc_global=FEA_LC_GLOBAL, lc_channel=FEA_LC_CHANNEL)
    print(f"[{dkey}] Built Gmsh P2 FEA mesh: {mesh.nelements} tris, D_h={D_h*1e3:.2f} mm", flush=True)

    records = []
    for m_dot in FLOW_RATES:
        flow = solve_navier_stokes_mac(fluid_mask, L_m, W_m, H_c, m_dot=m_dot, max_iter=25, tol=1e-5)
        W_pump = (m_dot / PROPS.rho_f) * flow["dP_Pa"]
        Re_in = PROPS.rho_f * flow["u_in_mean"] * (2.0 * SPEC.w_port * 1e-3 * H_c / (SPEC.w_port * 1e-3 + H_c)) / PROPS.mu_f

        cases_for_flow = list(HEAT_CASES)
        if abs(m_dot - 0.030) < 1e-9:
            cases_for_flow.append(("4C_hotspot", 360.0, True))

        for cname, Q_W, is_hotspot in cases_for_flow:
            q_flux = make_heat_flux_field(CFD_NY, CFD_NX, L_m, W_m, Q_W, hotspot=is_hotspot)
            th = solve_conjugate_heat_transfer(fluid_mask, flow, L_m, W_m, H_c, t_top, t_bot, q_flux, D_h)
            fea = solve_thermoelastic_fea(mesh, is_ch_el, th["T_s"], L_m, W_m)

            rec = {
                "design": dkey,
                "design_name": dinfo["name"],
                "m_dot_kg_s": m_dot,
                "Re_in": Re_in,
                "case": cname,
                "Q_W": Q_W,
                "hotspot": is_hotspot,
                "D_h_mm": D_h * 1e3,
                "dP_Pa": flow["dP_Pa"],
                "W_pump_mW": W_pump * 1e3,
                "T_max_C": th["T_max_C"],
                "T_min_C": th["T_min_C"],
                "T_mean_C": th["T_mean_C"],
                "dT_max_C": th["dT_max_C"],
                "T_std_C": th["T_std_C"],
                "T_out_C": th["T_out_C"],
                "Nu_global": th["Nu_global"],
                "energy_err": th["energy_err"],
                "mass_err": flow["mass_err"],
                "svm_active_max_MPa": fea["svm_active_max_MPa"],
                "svm_active_p99_MPa": fea["svm_active_p99_MPa"],
                "svm_global_max_MPa": fea["svm_global_max_MPa"],
                "svm_mean_MPa": fea["svm_mean_MPa"],
                "u_max_mm": fea["u_max_mm"],
                "SF_active": fea["SF_active"],
                "N_f_cycles": fea["N_f_cycles"],
                "fea_elems": fea["n_elems"],
            }
            records.append(rec)

            if abs(m_dot - 0.030) < 1e-9 and cname in ("4C", "6C", "4C_hotspot"):
                np.savez_compressed(
                    f"results/fields_{dkey}_{cname}.npz",
                    fluid_mask=fluid_mask,
                    u=flow["u"],
                    v=flow["v"],
                    speed=flow["speed"],
                    p=flow["p"],
                    T_s=th["T_s"],
                    T_f=th["T_f"],
                    mesh_p=mesh.p,
                    mesh_t=mesh.t,
                    is_ch_el=is_ch_el,
                    svm_elem_MPa=fea["svm_elem_MPa"],
                    u_mag_mm=fea["u_mag_mm"],
                )

    print(f"[{dkey}] Finished all 10 coupled cases in {time.time() - t0:.1f}s!", flush=True)
    return records


def run_all():
    os.makedirs("results", exist_ok=True)
    t_start = time.time()
    design_keys = ["parallel", "serpentine", "murray", "murray_sr"]

    all_records = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for recs in ex.map(run_single_design, design_keys):
            all_records.extend(recs)

    df = pd.DataFrame(all_records)

    # Compute normalized PEC and novel Thermo-Hydraulic-Mechanical Index (THMI) relative to Parallel baseline
    base_lookup = df[df["design"] == "parallel"].set_index(["m_dot_kg_s", "case"])
    pec_list, thmi_list = [], []
    for _, row in df.iterrows():
        b = base_lookup.loc[(row["m_dot_kg_s"], row["case"])]
        dp_ratio = row["dP_Pa"] / b["dP_Pa"]
        nu_ratio = row["Nu_global"] / b["Nu_global"]
        dt_ratio = b["dT_max_C"] / row["dT_max_C"]
        svm_ratio = b["svm_active_max_MPa"] / row["svm_active_max_MPa"]
        pec = nu_ratio / (dp_ratio ** (1.0 / 3.0))
        thmi = ((dt_ratio ** (1.0 / 3.0)) * (svm_ratio ** (1.0 / 3.0))) / (dp_ratio ** (1.0 / 3.0))
        pec_list.append(pec)
        thmi_list.append(thmi)

    df["PEC"] = pec_list
    df["THMI"] = thmi_list
    df.to_csv("results/parametric_results.csv", index=False)

    print(f"\n=== Completed all {len(df)} coupled CFD+FEA runs in {time.time() - t_start:.1f}s! ===", flush=True)
    print("\nSummary at nominal flow rate (m_dot = 0.030 kg/s, 6C = 720 W):", flush=True)
    sub = df[(df["case"] == "6C") & (np.isclose(df["m_dot_kg_s"], 0.030))]
    cols = ["design", "dP_Pa", "T_max_C", "dT_max_C", "Nu_global", "svm_active_max_MPa", "SF_active", "PEC", "THMI"]
    print(sub[cols].to_string(index=False), flush=True)


if __name__ == "__main__":
    run_all()
