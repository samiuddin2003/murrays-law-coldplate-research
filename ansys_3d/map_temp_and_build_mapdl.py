"""
Map converged 3D ANSYS Fluent solid temperature field onto the 3D ANSYS MAPDL SOLID186 mesh
and generate the headless MAPDL thermoelastic stress input script (.inp).

Also provides parsers for Fluent transcript metrics and MAPDL post-processing CSV outputs.
"""

import os
import re
from typing import Dict

import numpy as np
from scipy.spatial import cKDTree


def load_fluent_ascii_temperature(csv_path: str):
    """
    Load Fluent ASCII node-value export containing columns:
      nodenumber, x-coordinate, y-coordinate, z-coordinate, temperature
    Returns (xyz [N, 3] in meters, T_C [N] in Celsius).
    """
    xs, ys, zs, ts = [], [], [], []
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s[0].isalpha() or s.startswith("("):
                continue
            parts = re.split(r"[,\s]+", s)
            if len(parts) >= 5:
                try:
                    x = float(parts[1])
                    y = float(parts[2])
                    z = float(parts[3])
                    t_val = float(parts[4])
                except ValueError:
                    continue
                if t_val < 200.0:
                    continue
                xs.append(x)
                ys.append(y)
                zs.append(z)
                ts.append(t_val)
    if not xs:
        raise RuntimeError(f"No temperature data parsed from {csv_path}")
    xyz = np.column_stack([xs, ys, zs])
    T_raw = np.array(ts, dtype=np.float64)
    # Convert Kelvin to Celsius if values are in Kelvin (> 200)
    T_C = T_raw - 273.15 if float(np.mean(T_raw)) > 180.0 else T_raw
    return xyz, T_C


def build_mapdl_thermoelastic_input(
    cdb_path: str,
    solid_nodes_npy: str,
    fluent_temp_csv: str,
    out_inp_path: str,
    out_summary_txt: str,
    out_nodal_csv: str,
    T_ref_C: float = 25.0,
) -> Dict[str, float]:
    """
    Map Fluent 3D solid temperature onto every MAPDL SOLID186 node (exact for corners,
    inverse-distance weighted k=2 for midside nodes) and write the complete MAPDL batch script.
    """
    mapdl_xyz = np.load(solid_nodes_npy)  # (N_mapdl, 3)
    fluent_xyz, fluent_T_C = load_fluent_ascii_temperature(fluent_temp_csv)

    tree = cKDTree(fluent_xyz)
    dists, idxs = tree.query(mapdl_xyz, k=2)

    # Exact match for corners (dist < 1e-6 m), exact midpoint average for midside nodes
    w0 = np.where(dists[:, 0] < 1e-7, 1.0, 1.0 / np.maximum(dists[:, 0], 1e-12))
    w1 = np.where(dists[:, 0] < 1e-7, 0.0, 1.0 / np.maximum(dists[:, 1], 1e-12))
    T_mapdl_C = (w0 * fluent_T_C[idxs[:, 0]] + w1 * fluent_T_C[idxs[:, 1]]) / (w0 + w1)

    max_map_dist_mm = float(np.max(dists[:, 0]) * 1e3)
    bf_file = out_inp_path.replace(".inp", "_bf_temp.inp")
    with open(bf_file, "w", encoding="ascii") as f:
        for nid, temp_c in enumerate(T_mapdl_C, start=1):
            f.write(f"BF,{nid},TEMP,{temp_c:.4f}\n")

    cdb_abs = os.path.abspath(cdb_path)
    bf_abs = os.path.abspath(bf_file)
    summary_abs = os.path.abspath(out_summary_txt)
    nodal_abs = os.path.abspath(out_nodal_csv)

    inp_text = f"""/BATCH
/NOPR
/PREP7
/INPUT,'{cdb_abs}'

! Material 1: Aluminum 6061-T6 (SI units: Pa, m, C)
MP,EX,1,68.9e9
MP,PRXY,1,0.33
MP,ALPX,1,23.6e-6
MP,DENS,1,2700
TREF,{T_ref_C:.2f}

! Clamped M6 corner mounting bolt holes (exact match to 2D FEA Dirichlet BCs)
CMSEL,S,BOLT_NODES
D,ALL,UX,0
D,ALL,UY,0
D,ALL,UZ,0
ALLSEL,ALL

! Apply 3D Fluent solid temperature field onto all nodes
/INPUT,'{bf_abs}'
FINISH

/SOLU
ANTYPE,STATIC
EQSLV,SPARSE
SOLVE
FINISH

/POST1
SET,LAST

! 1. Global peak von Mises stress & max total displacement
ALLSEL,ALL
NSORT,S,EQV,0,0
*GET,SVM_GLOBAL_MAX,SORT,0,MAX
NSORT,U,SUM,0,0
*GET,USUM_MAX,SORT,0,MAX

! 2. Reaction force equilibrium check (pure thermal load -> sum of reactions must be ~0 N)
FSUM
*GET,FX_SUM,FSUM,0,ITEM,FX
*GET,FY_SUM,FSUM,0,ITEM,FY
*GET,FZ_SUM,FSUM,0,ITEM,FZ

! 3. Active-zone von Mises stress (excluding 15 mm corner bolt clamping singularities)
CMSEL,S,ACTIVE_NODES
ESLN,S,1
NSORT,S,EQV,0,0
*GET,SVM_ACTIVE_MAX,SORT,0,MAX
*GET,N_ACT,NODE,0,COUNT

! Export summary metrics
*CFOPEN,'{summary_abs}'
*VWRITE,SVM_GLOBAL_MAX,SVM_ACTIVE_MAX,USUM_MAX,FX_SUM,FY_SUM,FZ_SUM,N_ACT
('SVM_GLOBAL_MAX_PA=',E16.8,/,'SVM_ACTIVE_MAX_PA=',E16.8,/,'USUM_MAX_M=',E16.8,/,'FX_SUM_N=',E16.8,/,'FY_SUM_N=',E16.8,/,'FZ_SUM_N=',E16.8,/,'N_ACTIVE_NODES=',F12.1)
*CFCLOS

! Export top-surface (z = 6 mm) nodal x, y, von Mises stress, ux, uy, uz for plotting
ALLSEL,ALL
NSEL,S,LOC,Z,0.00595,0.00605
*GET,N_TOP,NODE,0,COUNT
*DIM,TOP_OUT,ARRAY,N_TOP,6
*VGET,TOP_OUT(1,1),NODE,,LOC,X
*VGET,TOP_OUT(1,2),NODE,,LOC,Y
*VGET,TOP_OUT(1,3),NODE,,S,EQV
*VGET,TOP_OUT(1,4),NODE,,U,X
*VGET,TOP_OUT(1,5),NODE,,U,Y
*VGET,TOP_OUT(1,6),NODE,,U,Z
*CFOPEN,'{nodal_abs}'
*VWRITE,'X_M','Y_M','SVM_PA','UX_M','UY_M','UZ_M'
(A12,',',A12,',',A14,',',A14,',',A14,',',A14)
*VWRITE,TOP_OUT(1,1),TOP_OUT(1,2),TOP_OUT(1,3),TOP_OUT(1,4),TOP_OUT(1,5),TOP_OUT(1,6)
(E14.6,',',E14.6,',',E14.6,',',E14.6,',',E14.6,',',E14.6)
*CFCLOS

FINISH
/EXIT,NOSAVE
"""
    os.makedirs(os.path.dirname(out_inp_path), exist_ok=True)
    with open(out_inp_path, "w", encoding="ascii") as f:
        f.write(inp_text)

    return {
        "n_mapdl_nodes": int(len(mapdl_xyz)),
        "n_fluent_nodes": int(len(fluent_xyz)),
        "T_mapped_min_C": float(np.min(T_mapdl_C)),
        "T_mapped_max_C": float(np.max(T_mapdl_C)),
        "max_map_dist_mm": max_map_dist_mm,
    }


def parse_mapdl_summary(summary_txt: str) -> Dict[str, float]:
    out = {}
    with open(summary_txt, "r", encoding="utf-8") as f:
        for line in f:
            if "=" in line:
                k, v = line.strip().split("=", 1)
                out[k.strip()] = float(v.strip())
    return {
        "svm_global_max_MPa": out["SVM_GLOBAL_MAX_PA"] * 1e-6,
        "svm_active_max_MPa": out["SVM_ACTIVE_MAX_PA"] * 1e-6,
        "u_max_mm": out["USUM_MAX_M"] * 1e3,
        "SF_active": 276.0 / (out["SVM_ACTIVE_MAX_PA"] * 1e-6),
        "SF_global": 276.0 / (out["SVM_GLOBAL_MAX_PA"] * 1e-6),
        "fx_sum_N": out["FX_SUM_N"],
        "fy_sum_N": out["FY_SUM_N"],
        "fz_sum_N": out["FZ_SUM_N"],
    }
