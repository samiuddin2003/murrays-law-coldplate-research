"""
Post-process all completed 3D ANSYS Fluent 2021 R2 (CHT) + 3D ANSYS MAPDL 2021 R2 (SOLID186)
simulations, compute 3-level Roache GCI, compare against the 2D Python baseline, and generate
publication-grade figure (figures/fig8_ansys_3d_validation.png) and CSV/JSON datasets.
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import pandas as pd

from ansys_3d.fluent_journal import parse_fluent_transcript
from ansys_3d.map_temp_and_build_mapdl import parse_mapdl_summary


FLUENT_LOGS = {
    ("parallel", "coarse"):   r"C:\Users\CiaRaTecH\AppData\Local\Temp\gemcad_cae_jobs\ansys_fluent_1798497824322\gemcad_stdout.log",
    ("parallel", "medium"):   r"C:\Users\CiaRaTecH\AppData\Local\Temp\gemcad_cae_jobs\ansys_fluent_1798498105768\gemcad_stdout.log",
    ("parallel", "fine"):     r"C:\Users\CiaRaTecH\AppData\Local\Temp\gemcad_cae_jobs\ansys_fluent_1798499727306\gemcad_stdout.log",
    ("serpentine", "medium"): r"C:\Users\CiaRaTecH\AppData\Local\Temp\gemcad_cae_jobs\ansys_fluent_1798498502370\gemcad_stdout.log",
    ("murray", "medium"):     r"C:\Users\CiaRaTecH\AppData\Local\Temp\gemcad_cae_jobs\ansys_fluent_1798498895988\gemcad_stdout.log",
    ("murray_sr", "medium"):  r"C:\Users\CiaRaTecH\AppData\Local\Temp\gemcad_cae_jobs\ansys_fluent_1798499295416\gemcad_stdout.log",
}

DESIGN_LABELS = {
    "parallel":   "Design A: Parallel",
    "serpentine": "Design B: Serpentine",
    "murray":     "Design C: Murray (Sharp)",
    "murray_sr":  "Design D: Murray-SR (Filleted)",
}


def compute_roache_gci(f_coarse: float, f_med: float, f_fine: float, n_coarse: int, n_med: int, n_fine: int):
    """Compute Roache's 3-level GCI with effective 3D refinement ratios r = (N_fine / N_coarse)^(1/3)."""
    r21 = (n_fine / n_med) ** (1.0 / 3.0)
    r32 = (n_med / n_coarse) ** (1.0 / 3.0)
    e21 = f_fine - f_med
    e32 = f_med - f_coarse

    if abs(e21) < 1e-12 or abs(e32) < 1e-12:
        return {"r21": r21, "r32": r32, "p_obs": 2.0, "GCI_fine_pct": 0.0, "GCI_med_pct": 0.0, "f_ext": f_fine}

    # Solve for observed order p (bounded to [0.5, 3.0] for numerical stability)
    ratio = abs(e32 / e21)
    s = 1.0 if (e32 / e21) > 0 else -1.0
    p = max(0.5, min(3.0, abs(math.log(ratio)) / math.log(r21))) if s > 0 and ratio > 1.0 else 1.5
    # Fixed-point refinement for non-uniform r21 != r32
    if s > 0 and ratio > 1.0:
        for _ in range(30):
            q = math.log((r21 ** p - s) / (r32 ** p - s))
            p_new = abs(math.log(ratio) + q) / math.log(r21)
            p = max(0.5, min(3.0, p_new))

    ea21 = abs(e21 / f_fine)
    ea32 = abs(e32 / f_med)
    gci_fine_pct = 1.25 * ea21 / (r21 ** p - 1.0) * 100.0
    gci_med_pct = 1.25 * ea32 / (r32 ** p - 1.0) * 100.0
    f_ext = (r21 ** p * f_fine - f_med) / (r21 ** p - 1.0)
    return {
        "r21": round(r21, 4),
        "r32": round(r32, 4),
        "p_obs": round(p, 3),
        "ea21_pct": round(ea21 * 100.0, 3),
        "ea32_pct": round(ea32 * 100.0, 3),
        "GCI_fine_pct": round(gci_fine_pct, 3),
        "GCI_med_pct": round(gci_med_pct, 3),
        "f_ext": round(f_ext, 4),
    }


def load_top_csv(path: str):
    """Load Fluent T_top_wall.csv (nodenumber, x, y, z, T_K) -> (x_mm, y_mm, T_C)."""
    df = pd.read_csv(path, skipinitialspace=True)
    x_mm = df.iloc[:, 1].to_numpy(dtype=float) * 1e3
    y_mm = df.iloc[:, 2].to_numpy(dtype=float) * 1e3
    t_c = df.iloc[:, 4].to_numpy(dtype=float) - 273.15
    valid = t_c > 0.0
    return x_mm[valid], y_mm[valid], t_c[valid]


def load_mapdl_top_csv(path: str):
    """Load MAPDL mapdl_top_nodal.csv (X_M, Y_M, SVM_PA, UX_M, UY_M, UZ_M) -> (x_mm, y_mm, svm_MPa)."""
    df = pd.read_csv(path, skipinitialspace=True)
    x_mm = df.iloc[:, 0].to_numpy(dtype=float) * 1e3
    y_mm = df.iloc[:, 1].to_numpy(dtype=float) * 1e3
    svm_mpa = df.iloc[:, 2].to_numpy(dtype=float) * 1e-6
    return x_mm, y_mm, svm_mpa


def main():
    records = []
    for (design, level), log_path in FLUENT_LOGS.items():
        meta_path = f"ansys_3d/meshes/{design}_{level}/{design}_{level}_meta.json"
        mapdl_sum_path = f"ansys_3d/runs/{design}_{level}_6C_0.030/mapdl_summary.txt"

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        fl = parse_fluent_transcript(log_path)
        mp = parse_mapdl_summary(mapdl_sum_path)

        m_dot = 0.030
        rho_f = 1069.0
        W_pump_mW = (m_dot / rho_f) * fl["dP_Pa"] * 1e3

        records.append({
            "design": design,
            "design_name": DESIGN_LABELS[design],
            "level": level,
            "fluent_cells": meta["n_total_cells"],
            "fluid_cells": meta["n_fluid_cells"],
            "solid_cells": meta["n_solid_cells"],
            "mapdl_elems": meta["mapdl_solid_elems"],
            "mapdl_nodes": meta["mapdl_solid_nodes"],
            "dP_Pa": fl["dP_Pa"],
            "W_pump_mW": W_pump_mW,
            "T_max_C": fl["T_max_C"],
            "T_min_C": fl["T_min_C"],
            "T_mean_C": fl["T_mean_C"],
            "dT_max_C": fl["dT_max_C"],
            "T_out_C": fl["T_out_C"],
            "Q_top_W": fl["Q_top_W"],
            "energy_err_pct": fl["energy_err_pct"],
            "svm_active_max_MPa": mp["svm_active_max_MPa"],
            "svm_global_max_MPa": mp["svm_global_max_MPa"],
            "u_max_mm": mp["u_max_mm"],
            "SF_active": mp["SF_active"],
            "SF_global": mp["SF_global"],
            "fx_sum_N": mp["fx_sum_N"],
            "fy_sum_N": mp["fy_sum_N"],
            "fz_sum_N": mp["fz_sum_N"],
        })

    df = pd.DataFrame(records)

    # Compute 3D THMI relative to Parallel (medium) baseline
    base = df[(df["design"] == "parallel") & (df["level"] == "medium")].iloc[0]
    thmi_list = []
    for _, row in df.iterrows():
        dp_ratio = row["dP_Pa"] / base["dP_Pa"]
        dt_ratio = base["dT_max_C"] / row["dT_max_C"]
        svm_ratio = base["svm_active_max_MPa"] / row["svm_active_max_MPa"]
        thmi = ((dt_ratio ** (1.0 / 3.0)) * (svm_ratio ** (1.0 / 3.0))) / (dp_ratio ** (1.0 / 3.0))
        thmi_list.append(thmi)
    df["THMI_3D"] = thmi_list

    os.makedirs("results", exist_ok=True)
    df.to_csv("results/ansys_3d_summary.csv", index=False)

    # 3-Level GCI on Parallel
    p_c = df[(df["design"] == "parallel") & (df["level"] == "coarse")].iloc[0]
    p_m = df[(df["design"] == "parallel") & (df["level"] == "medium")].iloc[0]
    p_f = df[(df["design"] == "parallel") & (df["level"] == "fine")].iloc[0]

    gci = {
        "mesh_cells": {
            "coarse": int(p_c["fluent_cells"]),
            "medium": int(p_m["fluent_cells"]),
            "fine": int(p_f["fluent_cells"]),
        },
        "dP_Pa": compute_roache_gci(p_c["dP_Pa"], p_m["dP_Pa"], p_f["dP_Pa"], p_c["fluent_cells"], p_m["fluent_cells"], p_f["fluent_cells"]),
        "T_max_C": compute_roache_gci(p_c["T_max_C"], p_m["T_max_C"], p_f["T_max_C"], p_c["fluent_cells"], p_m["fluent_cells"], p_f["fluent_cells"]),
        "T_mean_C": compute_roache_gci(p_c["T_mean_C"], p_m["T_mean_C"], p_f["T_mean_C"], p_c["fluent_cells"], p_m["fluent_cells"], p_f["fluent_cells"]),
        "svm_active_max_MPa": compute_roache_gci(p_c["svm_active_max_MPa"], p_m["svm_active_max_MPa"], p_f["svm_active_max_MPa"], p_c["mapdl_nodes"], p_m["mapdl_nodes"], p_f["mapdl_nodes"]),
        "u_max_mm": compute_roache_gci(p_c["u_max_mm"], p_m["u_max_mm"], p_f["u_max_mm"], p_c["mapdl_nodes"], p_m["mapdl_nodes"], p_f["mapdl_nodes"]),
    }
    with open("results/ansys_3d_gci.json", "w", encoding="utf-8") as f:
        json.dump(gci, f, indent=2)

    print("=== 3D ANSYS FLUENT + MAPDL SUMMARY (6C = 720 W, m_dot = 0.030 kg/s) ===")
    cols = ["design", "level", "fluent_cells", "dP_Pa", "T_max_C", "T_mean_C", "dT_max_C", "svm_active_max_MPa", "svm_global_max_MPa", "SF_active", "THMI_3D"]
    print(df[cols].to_string(index=False))
    print("\n=== 3-LEVEL 3D GCI (PARALLEL) ===")
    print(json.dumps(gci, indent=2))

    # --- Generate Publication Figure: fig8_ansys_3d_validation.png ---
    df2d = pd.read_csv("results/parametric_results.csv")
    df2d_6c = df2d[(df2d["case"] == "6C") & (np.isclose(df2d["m_dot_kg_s"], 0.030))].set_index("design")
    df3d_med = df[df["level"] == "medium"].set_index("design")

    fig = plt.figure(figsize=(15.5, 11.5), dpi=300)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.0, 1.05], hspace=0.36, wspace=0.24)
    design_order = ["parallel", "serpentine", "murray", "murray_sr"]
    short_names = ["A: Parallel", "B: Serpentine", "C: Murray (Sharp)", "D: Murray-SR"]

    # Row 1: 3D ANSYS Fluent Top-Wall Temperature Contours
    t_vmin, t_vmax = 35.0, 82.0
    for idx, d in enumerate(design_order):
        ax = fig.add_subplot(gs[0, idx])
        x_mm, y_mm, t_c = load_top_csv(f"ansys_3d/runs/{d}_medium_6C_0.030/T_top_wall.csv")
        triang = mtri.Triangulation(x_mm, y_mm)
        # Mask triangles spanning bolt holes
        xc = np.mean(x_mm[triang.triangles], axis=1)
        yc = np.mean(y_mm[triang.triangles], axis=1)
        mask = np.zeros(len(xc), dtype=bool)
        for bx, by in [(7, 7), (193, 7), (7, 113), (193, 113)]:
            mask |= (np.hypot(xc - bx, yc - by) < 3.15)
        triang.set_mask(mask)
        cf = ax.tricontourf(triang, t_c, levels=np.linspace(t_vmin, t_vmax, 25), cmap="inferno", extend="both")
        ax.set_aspect("equal")
        ax.set_xlim(0, 200); ax.set_ylim(0, 120)
        ax.set_title(f"{short_names[idx]}\n$T_{{max}}={df3d_med.loc[d,'T_max_C']:.1f}^\\circ$C, $\\Delta P={df3d_med.loc[d,'dP_Pa']:.0f}$ Pa", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("x [mm]", fontsize=8)
        if idx == 0:
            ax.set_ylabel("y [mm]\n(Fluent 3D $T_{top}$)", fontsize=8.5, fontweight="bold")
        ax.tick_params(labelsize=7.5)
    cax1 = fig.add_axes([0.92, 0.68, 0.012, 0.20])
    cb1 = fig.colorbar(cf, cax=cax1)
    cb1.set_label("Top-Wall Temp. [°C]", fontsize=8.5)

    # Row 2: 3D ANSYS MAPDL Top-Surface von Mises Stress Contours
    s_vmin, s_vmax = 0.0, 220.0
    for idx, d in enumerate(design_order):
        ax = fig.add_subplot(gs[1, idx])
        x_mm, y_mm, svm = load_mapdl_top_csv(f"ansys_3d/runs/{d}_medium_6C_0.030/mapdl_top_nodal.csv")
        triang = mtri.Triangulation(x_mm, y_mm)
        xc = np.mean(x_mm[triang.triangles], axis=1)
        yc = np.mean(y_mm[triang.triangles], axis=1)
        mask = np.zeros(len(xc), dtype=bool)
        for bx, by in [(7, 7), (193, 7), (7, 113), (193, 113)]:
            mask |= (np.hypot(xc - bx, yc - by) < 3.15)
        triang.set_mask(mask)
        cf2 = ax.tricontourf(triang, np.clip(svm, s_vmin, s_vmax), levels=np.linspace(s_vmin, s_vmax, 23), cmap="turbo", extend="max")
        ax.set_aspect("equal")
        ax.set_xlim(0, 200); ax.set_ylim(0, 120)
        ax.set_title(f"$\\sigma_{{vM,act}}={df3d_med.loc[d,'svm_active_max_MPa']:.1f}$ MPa (SF={df3d_med.loc[d,'SF_active']:.2f})", fontsize=9.0)
        ax.set_xlabel("x [mm]", fontsize=8)
        if idx == 0:
            ax.set_ylabel("y [mm]\n(MAPDL 3D $\\sigma_{vM}$)", fontsize=8.5, fontweight="bold")
        ax.tick_params(labelsize=7.5)
    cax2 = fig.add_axes([0.92, 0.39, 0.012, 0.20])
    cb2 = fig.colorbar(cf2, cax=cax2)
    cb2.set_label("von Mises Stress [MPa]", fontsize=8.5)

    # Row 3 Left (cols 0-1): 2D Python vs 3D ANSYS THMI & Stress Comparison
    ax_bar = fig.add_subplot(gs[2, 0:2])
    x = np.arange(4)
    w = 0.34
    thmi_2d = [df2d_6c.loc[d, "THMI"] for d in design_order]
    thmi_3d = [df3d_med.loc[d, "THMI_3D"] for d in design_order]
    b1 = ax_bar.bar(x - w/2, thmi_2d, width=w, label="2D Depth-Averaged Model", color="#4C72B0", alpha=0.85, edgecolor="k")
    b2 = ax_bar.bar(x + w/2, thmi_3d, width=w, label="3D ANSYS Fluent + MAPDL", color="#DD8452", alpha=0.95, edgecolor="k")
    ax_bar.axhline(1.0, color="gray", ls="--", lw=1.0)
    for bar in b1:
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    for bar in b2:
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(short_names, fontsize=8.5)
    ax_bar.set_ylabel("Thermo-Hydraulic-Mechanical Index (THMI)", fontsize=9, fontweight="bold")
    ax_bar.set_title("(a) 2D Reduced-Order vs. Full 3D ANSYS THMI Ranking (6C, 0.030 kg/s)", fontsize=9.5, fontweight="bold")
    ax_bar.set_ylim(0, 1.78)
    ax_bar.legend(fontsize=8.5, loc="upper left")
    ax_bar.grid(axis="y", alpha=0.3)

    # Row 3 Right (cols 2-3): 3-Level 3D Mesh Convergence (GCI) on Parallel
    ax_gci = fig.add_subplot(gs[2, 2:4])
    cells_k = [p_c["fluent_cells"] / 1e3, p_m["fluent_cells"] / 1e3, p_f["fluent_cells"] / 1e3]
    tmax_vals = [p_c["T_max_C"], p_m["T_max_C"], p_f["T_max_C"]]
    svm_vals = [p_c["svm_active_max_MPa"], p_m["svm_active_max_MPa"], p_f["svm_active_max_MPa"]]
    ax_gci2 = ax_gci.twinx()
    l1 = ax_gci.plot(cells_k, tmax_vals, "o-", color="#C44E52", lw=2, ms=7, label=f"$T_{{max}}$ (GCI$_{{fine}}$={gci['T_max_C']['GCI_fine_pct']:.2f}%)")
    l2 = ax_gci2.plot(cells_k, svm_vals, "s--", color="#2B5C8F", lw=2, ms=7, label=f"$\\sigma_{{vM,act}}$ (GCI$_{{fine}}$={gci['svm_active_max_MPa']['GCI_fine_pct']:.2f}%)")
    ax_gci.set_xlabel("3D Conformal Prism Mesh Size [k cells]", fontsize=9, fontweight="bold")
    ax_gci.set_ylabel("Peak Top-Wall Temp. $T_{max}$ [°C]", color="#C44E52", fontsize=9, fontweight="bold")
    ax_gci2.set_ylabel("Active-Zone Stress $\\sigma_{vM,act}$ [MPa]", color="#2B5C8F", fontsize=9, fontweight="bold")
    ax_gci.set_title("(b) 3-Level 3D ANSYS Grid Convergence Study (Design A: Parallel)", fontsize=9.5, fontweight="bold")
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax_gci.legend(lines, labels, fontsize=8.5, loc="upper right")
    ax_gci.grid(alpha=0.3)

    fig.suptitle("Full 3D ANSYS Fluent (CHT) + ANSYS Mechanical APDL (SOLID186) Verification at 6C (720 W, 0.030 kg/s)", fontsize=12, fontweight="bold", y=0.98)
    os.makedirs("figures", exist_ok=True)
    out_fig = "figures/fig8_ansys_3d_validation.png"
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved publication figure -> {out_fig}")


if __name__ == "__main__":
    main()
