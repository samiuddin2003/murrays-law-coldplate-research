"""
Publication-Grade (300 DPI) Figure Generation Suite for Elsevier Manuscript.

Generates 7 figures in figures/:
  fig1_geometries.png          : 4 area-matched cold plate topologies + junction fillet zoom
  fig2_validation_gci.png      : Shah-London analytical CFD validation + 3-level GCI study
  fig3_cfd_velocity.png        : Velocity magnitude contours + streamlines (4C, 0.030 kg/s)
  fig4_temperature_contours.png: Solid plate temperature contours at 6C fast charge
  fig5_thermal_stress.png      : FEA von Mises thermal stress contours at 6C + bifurcation zoom
  fig6_parametric_curves.png   : dP, T_max, sigma_vM, and PEC vs THMI parametric trends
  fig7_pareto_hotspot.png      : Multi-objective Pareto trade-off + 4C localized hotspot results
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.tri as mtri
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd

from src.fea_solver import BOLT_CENTERS_M, BOLT_RADIUS_M
from src.geometry import SPEC, get_all_designs
from src.validation import shah_london_fRe


# Elsevier-friendly clean scientific styling
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": False,
})

ORDER = ["parallel", "serpentine", "murray", "murray_sr"]
LABELS = {
    "parallel": "Design A: Parallel",
    "serpentine": "Design B: Serpentine",
    "murray": "Design C: Murray's Law",
    "murray_sr": "Design D: Murray-SR (Proposed)",
}
SHORT_LABELS = {
    "parallel": "Parallel",
    "serpentine": "Serpentine",
    "murray": "Murray",
    "murray_sr": "Murray-SR",
}
COLORS = {
    "parallel": "#4E79A7",
    "serpentine": "#E15759",
    "murray": "#F28E2B",
    "murray_sr": "#2CA02C",
}
MARKERS = {
    "parallel": "s",
    "serpentine": "^",
    "murray": "D",
    "murray_sr": "o",
}


def plot_fig1_geometries():
    designs = get_all_designs()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), constrained_layout=True)

    for ax, key in zip(axes.ravel(), ORDER):
        d = designs[key]
        poly = d["fluid_poly"]
        # Solid plate background
        ax.add_patch(patches.Rectangle((0, 0), SPEC.L, SPEC.W, facecolor="#D9DEE5", edgecolor="#222222", lw=1.2))
        # Fluid polygon exterior
        x, y = poly.exterior.xy
        ax.fill(x, y, facecolor="#2B7BBA", edgecolor="#0F3557", lw=0.8)
        for ring in poly.interiors:
            rx, ry = ring.xy
            ax.fill(rx, ry, facecolor="#D9DEE5", edgecolor="#0F3557", lw=0.8)
        # 4 M6 corner bolt holes
        for bx_m, by_m in BOLT_CENTERS_M:
            ax.add_patch(patches.Circle((bx_m * 1e3, by_m * 1e3), BOLT_RADIUS_M * 1e3,
                                        facecolor="white", edgecolor="#333333", lw=1.0, hatch="////"))
        # Inlet / outlet arrows
        ax.annotate("", xy=(10, 60), xytext=(-10, 60),
                    arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=2.0), annotation_clip=False)
        ax.annotate("", xy=(212, 60), xytext=(192, 60),
                    arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=2.0), annotation_clip=False)

        ax.set_xlim(-2, SPEC.L + 2)
        ax.set_ylim(-2, SPEC.W + 2)
        ax.set_aspect("equal")
        ax.set_title(f"{LABELS[key]}  ($\\phi_f = {d['phi']:.3f}$)", fontweight="bold")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")

        # Add zoomed inset on bifurcation crotch for Design C and Design D
        if key in ("murray", "murray_sr"):
            axins = inset_axes(ax, width="30%", height="34%", loc="lower right", borderpad=1.0)
            axins.add_patch(patches.Rectangle((0, 0), SPEC.L, SPEC.W, facecolor="#D9DEE5"))
            axins.fill(x, y, facecolor="#2B7BBA", edgecolor="#0F3557", lw=0.9)
            for ring in poly.interiors:
                rx, ry = ring.xy
                axins.fill(rx, ry, facecolor="#D9DEE5", edgecolor="#0F3557", lw=0.9)
            axins.set_xlim(12, 46)
            axins.set_ylim(42, 78)
            axins.set_xticks([])
            axins.set_yticks([])
            for sp_name in axins.spines.values():
                sp_name.set_edgecolor("#C62828" if key == "murray" else "#1B5E20")
                sp_name.set_linewidth(1.5)
            axins.set_title("Sharp crotch" if key == "murray" else "R=2.4 mm fillet", fontsize=7.5, pad=2)

    fig.savefig("figures/fig1_geometries.png")
    plt.close(fig)
    print("Saved figures/fig1_geometries.png")


def plot_fig2_validation_gci():
    with open("results/validation.json") as f:
        val = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)

    # (a) Shah-London analytical curve vs numerical CFD points
    a_curve = np.linspace(0.15, 0.60, 100)
    fRe_curve = [shah_london_fRe(a) for a in a_curve]
    ax1.plot(a_curve, fRe_curve, "k-", lw=2.0, label="Shah & London (1978) Analytical")

    a_pts = [r["alpha_star"] for r in val["cfd_shah_london"]]
    fRe_pts = [r["fRe_num"] for r in val["cfd_shah_london"]]
    errs = [r["rel_err_pct"] for r in val["cfd_shah_london"]]
    ax1.scatter(a_pts, fRe_pts, s=75, c="#D62728", zorder=5, label="Present Staggered-MAC CFD")
    for a, y, e in zip(a_pts, fRe_pts, errs):
        ax1.annotate(f"{e:.2f}% err", (a, y), textcoords="offset points", xytext=(0, -14),
                     ha="center", fontsize=8, color="#8B0000")
    ax1.set_xlabel("Channel Aspect Ratio $\\alpha^* = H_c / w$ [-]")
    ax1.set_ylabel("Poiseuille Number $f \\cdot Re$ [-]")
    ax1.set_title("(a) CFD Validation: Laminar Rectangular Duct", fontweight="bold")
    ax1.set_ylim(57.5, 81.5)
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend(loc="upper right")

    # (b) 3-Level Grid Independence Study
    lvls = val["mesh_independence"]["levels"]
    gci = val["mesh_independence"]["gci"]
    cells = [r["cfd_cells"] / 1000.0 for r in lvls]
    fine = lvls[-1]
    for metric, lbl, col, mk in [
        ("dP_Pa", f"$\\Delta P$ (GCI={gci['dP_Pa']['GCI_fine_pct']:.2f}%)", "#1F77B4", "o"),
        ("T_max_C", f"$T_{{max}}$ (GCI={gci['T_max_C']['GCI_fine_pct']:.2f}%)", "#D62728", "s"),
        ("svm_active_MPa", f"$\\sigma_{{vM,act}}$ (GCI={gci['svm_active_MPa']['GCI_fine_pct']:.2f}%)", "#2CA02C", "^"),
    ]:
        norm_vals = [r[metric] / fine[metric] for r in lvls]
        ax2.plot(cells, norm_vals, marker=mk, lw=1.8, ms=7, color=col, label=lbl)

    ax2.axhline(1.0, color="gray", ls=":", lw=1.0)
    ax2.set_xlabel("CFD Grid Size [$\\times 10^3$ cells]")
    ax2.set_ylabel("Normalized Value (Relative to Fine Grid)")
    ax2.set_title("(b) 3-Level Grid Independence Study (Design D, 4C)", fontweight="bold")
    ax2.set_ylim(0.92, 1.56)
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.legend(loc="best")

    fig.savefig("figures/fig2_validation_gci.png")
    plt.close(fig)
    print("Saved figures/fig2_validation_gci.png")


def plot_fig3_cfd_velocity(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), constrained_layout=True)
    sub = df[(df["case"] == "4C") & (np.isclose(df["m_dot_kg_s"], 0.030))].set_index("design")

    # Compute common robust color scale (98th percentile across designs)
    vmax = 0.0
    fields = {}
    for key in ORDER:
        d = np.load(f"results/fields_{key}_4C.npz")
        fields[key] = d
        vmax = max(vmax, float(np.percentile(d["speed"][d["fluid_mask"]], 98.5)))

    im = None
    for ax, key in zip(axes.ravel(), ORDER):
        d = fields[key]
        spd = np.where(d["fluid_mask"], d["speed"], np.nan)
        ny, nx = spd.shape
        x = np.linspace(0, SPEC.L, nx)
        y = np.linspace(0, SPEC.W, ny)

        ax.set_facecolor("#2A2E35")
        im = ax.imshow(spd, origin="lower", extent=[0, SPEC.L, 0, SPEC.W],
                       cmap="viridis", vmin=0.0, vmax=vmax, aspect="equal")
        # Streamlines
        ax.streamplot(x, y, d["u"], d["v"], color="white", density=1.15, linewidth=0.55, arrowsize=0.65)
        dp_val = sub.loc[key, "dP_Pa"]
        ax.set_title(f"{LABELS[key]}  ($\\Delta P = {dp_val:.0f}$ Pa)", fontweight="bold")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")

    cbar = fig.colorbar(im, ax=axes, shrink=0.88, pad=0.02)
    cbar.set_label("Coolant Velocity Magnitude $|\\mathbf{u}|$ [m/s]")
    fig.savefig("figures/fig3_cfd_velocity.png")
    plt.close(fig)
    print("Saved figures/fig3_cfd_velocity.png")


def plot_fig4_temperature_contours(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), constrained_layout=True)
    sub = df[(df["case"] == "6C") & (np.isclose(df["m_dot_kg_s"], 0.030))].set_index("design")

    fields = {k: np.load(f"results/fields_{k}_6C.npz") for k in ORDER}
    tmin = min(float(np.min(fields[k]["T_s"])) for k in ORDER)
    tmax = max(float(np.max(fields[k]["T_s"])) for k in ORDER)

    im = None
    for ax, key in zip(axes.ravel(), ORDER):
        d = fields[key]
        T_s = d["T_s"]
        im = ax.imshow(T_s, origin="lower", extent=[0, SPEC.L, 0, SPEC.W],
                       cmap="inferno", vmin=tmin, vmax=tmax, aspect="equal")
        # Overlay subtle channel outline
        ax.contour(d["fluid_mask"].astype(float), levels=[0.5], origin="lower",
                   extent=[0, SPEC.L, 0, SPEC.W], colors="white", linewidths=0.5, alpha=0.55)
        row = sub.loc[key]
        ax.set_title(
            f"{LABELS[key]}\n$T_{{max}} = {row['T_max_C']:.1f}^\\circ$C, $\\Delta T_{{max}} = {row['dT_max_C']:.1f}^\\circ$C",
            fontweight="bold", fontsize=9.5,
        )
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")

    cbar = fig.colorbar(im, ax=axes, shrink=0.88, pad=0.02)
    cbar.set_label("Cold Plate Surface Temperature $T_s$ [$^\\circ$C] (6C, 720 W)")
    fig.savefig("figures/fig4_temperature_contours.png")
    plt.close(fig)
    print("Saved figures/fig4_temperature_contours.png")


def plot_fig5_thermal_stress(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.4), constrained_layout=True)
    sub = df[(df["case"] == "6C") & (np.isclose(df["m_dot_kg_s"], 0.030))].set_index("design")

    fields = {k: np.load(f"results/fields_{k}_6C.npz") for k in ORDER}
    # Use 99.5th percentile across active region so color scale clearly shows channel/junction stresses
    vmax = max(float(sub.loc[k, "svm_active_max_MPa"]) for k in ORDER) * 1.05

    tpc = None
    for ax, key in zip(axes.ravel(), ORDER):
        d = fields[key]
        p_mm = d["mesh_p"] * 1e3
        t = d["mesh_t"].T
        tri = mtri.Triangulation(p_mm[0], p_mm[1], t)
        svm = d["svm_elem_MPa"]

        tpc = ax.tripcolor(tri, facecolors=svm, cmap="plasma", vmin=0.0, vmax=vmax, shading="flat")
        # Mark bolt holes cleanly
        for bx_m, by_m in BOLT_CENTERS_M:
            ax.add_patch(patches.Circle((bx_m * 1e3, by_m * 1e3), BOLT_RADIUS_M * 1e3,
                                        facecolor="white", edgecolor="black", lw=0.8))

        row = sub.loc[key]
        ax.set_xlim(0, SPEC.L)
        ax.set_ylim(0, SPEC.W)
        ax.set_aspect("equal")
        ax.set_title(
            f"{LABELS[key]}\nActive $\\sigma_{{vM,max}} = {row['svm_active_max_MPa']:.1f}$ MPa (SF = {row['SF_active']:.2f})",
            fontweight="bold", fontsize=9.5,
        )
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")

        # Zoomed junction stress inset for Design C vs Design D
        if key in ("murray", "murray_sr"):
            axins = inset_axes(ax, width="30%", height="34%", loc="lower right", borderpad=0.9)
            axins.tripcolor(tri, facecolors=svm, cmap="plasma", vmin=0.0, vmax=vmax, shading="flat")
            axins.set_xlim(12, 46)
            axins.set_ylim(42, 78)
            axins.set_xticks([])
            axins.set_yticks([])
            for sp_name in axins.spines.values():
                sp_name.set_edgecolor("white")
                sp_name.set_linewidth(1.5)
            axins.set_title("Junction zoom", fontsize=7.5, color="black",
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.85))

    cbar = fig.colorbar(tpc, ax=axes, shrink=0.88, pad=0.02)
    cbar.set_label("von Mises Thermal Stress $\\sigma_{vM}$ [MPa] (6C Fast Charge)")
    fig.savefig("figures/fig5_thermal_stress.png")
    plt.close(fig)
    print("Saved figures/fig5_thermal_stress.png")


def plot_fig6_parametric_curves(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), constrained_layout=True)

    # (a) Pressure drop vs mass flow rate (4C)
    ax = axes[0, 0]
    sub_dp = df[df["case"] == "4C"]
    for key in ORDER:
        g = sub_dp[sub_dp["design"] == key].sort_values("m_dot_kg_s")
        ax.plot(g["m_dot_kg_s"] * 1e3, g["dP_Pa"] / 1e3, marker=MARKERS[key], color=COLORS[key],
                lw=2.0, ms=6.5, label=SHORT_LABELS[key])
    ax.set_xlabel("Coolant Mass Flow Rate $\\dot{m}$ [g/s]")
    ax.set_ylabel("Pressure Drop $\\Delta P$ [kPa]")
    ax.set_title("(a) Hydraulic Resistance vs. Flow Rate", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend()

    # (b) Peak temperature & dT_max vs C-rate at m_dot=0.030 kg/s
    ax = axes[0, 1]
    sub_c = df[(df["case"].isin(["2C", "4C", "6C"])) & (np.isclose(df["m_dot_kg_s"], 0.030))]
    x_c = [2, 4, 6]
    for key in ORDER:
        g = sub_c[sub_c["design"] == key].set_index("case").loc[["2C", "4C", "6C"]]
        ax.plot(x_c, g["T_max_C"], marker=MARKERS[key], color=COLORS[key], lw=2.0, ms=6.5, label=SHORT_LABELS[key])
    ax.axhline(45.0, color="#B71C1C", ls="--", lw=1.1, label="Recommended EV Limit (45$^\\circ$C)")
    ax.set_xticks(x_c)
    ax.set_xticklabels(["2C\n(120 W)", "4C\n(360 W)", "6C\n(720 W)"])
    ax.set_ylabel("Peak Plate Temperature $T_{max}$ [$^\\circ$C]")
    ax.set_title("(b) Thermal Performance vs. Fast-Charge Rate", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.6)

    # (c) Peak active von Mises stress vs C-rate at m_dot=0.030 kg/s
    ax = axes[1, 0]
    for key in ORDER:
        g = sub_c[sub_c["design"] == key].set_index("case").loc[["2C", "4C", "6C"]]
        ax.plot(x_c, g["svm_active_max_MPa"], marker=MARKERS[key], color=COLORS[key],
                lw=2.0, ms=6.5, label=SHORT_LABELS[key])
    ax.set_xticks(x_c)
    ax.set_xticklabels(["2C\n(120 W)", "4C\n(360 W)", "6C\n(720 W)"])
    ax.set_ylabel("Active Peak von Mises Stress $\\sigma_{vM,max}$ [MPa]")
    ax.set_title("(c) Thermo-Mechanical Stress vs. Charge Rate", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="upper left")

    # (d) PEC vs Novel THMI at 6C & 4C-Hotspot (m_dot=0.030 kg/s)
    ax = axes[1, 1]
    sub_6c = df[(df["case"] == "6C") & (np.isclose(df["m_dot_kg_s"], 0.030))].set_index("design").loc[ORDER]
    sub_hs = df[(df["case"] == "4C_hotspot") & (np.isclose(df["m_dot_kg_s"], 0.030))].set_index("design").loc[ORDER]
    idx = np.arange(len(ORDER))
    w = 0.26
    ax.bar(idx - w, sub_6c["PEC"], width=w, color="#76B7B2", edgecolor="black", lw=0.6, label="PEC (6C, Thermal-Hydraulic)")
    ax.bar(idx, sub_6c["THMI"], width=w, color="#2CA02C", edgecolor="black", lw=0.6, label="THMI (6C, Coupled)")
    ax.bar(idx + w, sub_hs["THMI"], width=w, color="#FF9DA7", edgecolor="black", lw=0.6, label="THMI (4C Hotspot)")
    ax.axhline(1.0, color="gray", ls="--", lw=1.0)
    ax.set_xticks(idx)
    ax.set_xticklabels([SHORT_LABELS[k] for k in ORDER])
    ax.set_ylim(0.0, 1.42)
    ax.set_ylabel("Normalized Performance Index [-]")
    ax.set_title("(d) Conventional PEC vs. Proposed THMI", fontweight="bold")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=7.6)

    fig.savefig("figures/fig6_parametric_curves.png")
    plt.close(fig)
    print("Saved figures/fig6_parametric_curves.png")


def plot_fig7_pareto_hotspot(df: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2), constrained_layout=True)

    # (a) 3-way Pareto front at 6C across all 3 flow rates
    sub = df[df["case"] == "6C"]
    offsets = {"parallel": (8, 4), "serpentine": (6, 8), "murray": (10, 7), "murray_sr": (10, -10)}
    for key in ORDER:
        g = sub[sub["design"] == key].sort_values("m_dot_kg_s")
        ax1.scatter(g["dP_Pa"] / 1e3, g["dT_max_C"], s=g["svm_active_max_MPa"] * 1.4,
                    color=COLORS[key], marker=MARKERS[key], edgecolor="black", lw=0.8,
                    alpha=0.88, label=SHORT_LABELS[key], zorder=4)
        ax1.plot(g["dP_Pa"] / 1e3, g["dT_max_C"], color=COLORS[key], ls="--", lw=1.1, alpha=0.7)
        mid = g[np.isclose(g["m_dot_kg_s"], 0.030)].iloc[0]
        ax1.annotate(f"{mid['svm_active_max_MPa']:.0f} MPa",
                     (mid["dP_Pa"] / 1e3, mid["dT_max_C"]),
                     textcoords="offset points", xytext=offsets[key], fontsize=7.8, fontweight="bold",
                     color=COLORS[key])

    ax1.set_xlabel("Pressure Drop $\\Delta P$ [kPa] (Lower is Better)")
    ax1.set_ylabel("Max Surface Temp. Difference $\\Delta T_{max}$ [$^\\circ$C]")
    ax1.set_title("(a) 3-Way Pareto Front at 6C (Marker Size $\\propto \\sigma_{vM}$)", fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend(loc="upper right")

    # (b) Localized 4C Hotspot Comparison
    sub_hs = df[(df["case"] == "4C_hotspot") & (np.isclose(df["m_dot_kg_s"], 0.030))].set_index("design").loc[ORDER]
    idx = np.arange(len(ORDER))
    w = 0.35
    ax2_r = ax2.twinx()
    b1 = ax2.bar(idx - w / 2, sub_hs["dT_max_C"], width=w, color="#F28E2B", edgecolor="black", lw=0.7,
                 label="$\\Delta T_{max}$ [$^\\circ$C] (left)")
    b2 = ax2_r.bar(idx + w / 2, sub_hs["svm_active_max_MPa"], width=w, color="#4E79A7", edgecolor="black", lw=0.7,
                   label="Active $\\sigma_{vM,max}$ [MPa] (right)")
    ax2.set_xticks(idx)
    ax2.set_xticklabels([SHORT_LABELS[k] for k in ORDER])
    ax2.set_ylim(0.0, 22.5)
    ax2_r.set_ylim(0.0, 102.0)
    ax2.set_ylabel("Hotspot Temp. Non-Uniformity $\\Delta T_{max}$ [$^\\circ$C]", color="#C86400")
    ax2_r.set_ylabel("Active Peak von Mises Stress $\\sigma_{vM,max}$ [MPa]", color="#2A4D6E")
    ax2.set_title("(b) Non-Uniform 4C Cell-Tab Hotspot Case", fontweight="bold")
    ax2.grid(True, axis="y", ls="--", alpha=0.35)
    lines = [b1, b2]
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.8)

    fig.savefig("figures/fig7_pareto_hotspot.png")
    plt.close(fig)
    print("Saved figures/fig7_pareto_hotspot.png")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    df = pd.read_csv("results/parametric_results.csv")
    plot_fig1_geometries()
    plot_fig2_validation_gci()
    plot_fig3_cfd_velocity(df)
    plot_fig4_temperature_contours(df)
    plot_fig5_thermal_stress(df)
    plot_fig6_parametric_curves(df)
    plot_fig7_pareto_hotspot(df)
    print("All 7 publication-grade figures generated successfully!")
