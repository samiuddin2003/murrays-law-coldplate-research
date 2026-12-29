"""
ANSYS Fluent 2021 R2 TUI Journal Builder & Transcript Parser for 3D CHT Cold Plate Simulations.
"""

import json
import os
import re
from typing import Dict


def build_fluent_cht_journal(
    msh_path: str,
    meta_json_path: str,
    out_dir: str,
    m_dot_kg_s: float = 0.030,
    Q_W: float = 720.0,
    n_iter: int = 350,
    hotspot: bool = False,
) -> Dict[str, str]:
    """
    Build a complete ANSYS Fluent 2021 R2 TUI journal for steady 3D laminar CHT.
    Exact material properties match src/cfd_solver.py:
      - Coolant: 50/50 Water-EG (rho=1069, cp=3323, k=0.389, mu=0.00258, T_in=298.15 K)
      - Solid  : Al 6061-T6     (rho=2700, cp=896,  k=167)
    """
    with open(meta_json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    top_area_m2 = float(meta["top_area_m2"])
    q_flux = Q_W / top_area_m2  # Exact heat flux so integral over top_heat_wall == Q_W

    os.makedirs(out_dir, exist_ok=True)
    msh_abs = os.path.abspath(msh_path).replace("\\", "/")
    t_solid_csv = os.path.abspath(os.path.join(out_dir, "T_solid_nodes.csv")).replace("\\", "/")
    t_top_csv = os.path.abspath(os.path.join(out_dir, "T_top_wall.csv")).replace("\\", "/")
    cas_out = os.path.abspath(os.path.join(out_dir, "solved_cht.cas.h5")).replace("\\", "/")

    if hotspot:
        # Match make_heat_flux_field in src/cfd_solver.py:
        # bump = 1 + 1.8 * exp(-(((x/L - 0.62)/0.14)^2 + ((y/W - 0.28)/0.18)^2))
        # Numerical mean over [0, L] x [0, W] is ~1.13946 -> normalized to exact Q_W
        # Use Fluent Named Expression
        expr_norm = 1.13946
        q_base = q_flux / expr_norm
        top_bc_lines = (
            f'/define/named-expressions/add q_hotspot definition '
            f'"{q_base:.4f} [W m^-2] * (1.0 + 1.8 * exp(-(((Position.x / 0.200 [m] - 0.62) / 0.14)^2 + ((Position.y / 0.120 [m] - 0.28) / 0.18)^2)))" q\n'
            f'/define/boundary-conditions/set/wall top_heat_wall () thermal-bc yes heat-flux heat-flux no "q_hotspot" q'
        )
    else:
        top_bc_lines = (
            f'/define/boundary-conditions/set/wall top_heat_wall () thermal-bc yes heat-flux heat-flux no {q_flux:.4f} q'
        )

    journal = f"""/file/set-batch-options no yes no
/file/read-case "{msh_abs}"
/mesh/check
/define/models/viscous/laminar yes
/define/models/energy yes no no no yes
/define/materials/change-create air water-eg-50-50 yes constant 1069 yes constant 3323 yes constant 0.389 yes constant 0.00258 no no no no
/define/materials/change-create aluminum al-6061-t6 yes constant 2700 yes constant 896 yes constant 167 no
/define/boundary-conditions/set/fluid fluid_coolant () material yes water-eg-50-50 q
/define/boundary-conditions/set/solid solid_al6061 () material yes al-6061-t6 q
/define/boundary-conditions/set/mass-flow-inlet inlet () mass-flow no {m_dot_kg_s:.6f} t0 no 298.15 q
/define/boundary-conditions/set/pressure-outlet outlet () gauge-pressure no 0 t0 no 298.15 q
{top_bc_lines}
/define/boundary-conditions/set/wall bottom_amb_wall () thermal-bc yes convection convective-heat-transfer-coefficient no 5.0 tinf no 298.15 q
/solve/set/p-v-coupling 24
/solve/set/courant-number 30
/solve/set/discretization-scheme/pressure 12
/solve/set/discretization-scheme/mom 1
/solve/set/discretization-scheme/temperature 1
/solve/monitors/residual/convergence-criteria 1e-6 1e-6 1e-6 1e-6 1e-8
/solve/initialize/hyb-initialization
/solve/iterate {n_iter}
/report/surface-integrals/area-weighted-avg inlet () pressure no
/report/surface-integrals/area-weighted-avg outlet () pressure no
/report/surface-integrals/facet-max top_heat_wall () temperature no
/report/surface-integrals/facet-min top_heat_wall () temperature no
/report/surface-integrals/area-weighted-avg top_heat_wall () temperature no
/report/surface-integrals/mass-weighted-avg outlet () temperature no
/report/fluxes/heat-transfer yes no
/report/fluxes/mass-flow yes no
/file/write-case-data "{cas_out}" yes
/file/export/ascii "{t_solid_csv}" () yes temperature () no
/file/export/ascii "{t_top_csv}" top_heat_wall () yes temperature () no
/exit yes
"""
    jou_path = os.path.join(out_dir, "run_cht.jou")
    with open(jou_path, "w", encoding="ascii") as f:
        f.write(journal)

    return {
        "journal_text": journal,
        "journal_path": jou_path,
        "t_solid_csv": t_solid_csv,
        "t_top_csv": t_top_csv,
        "cas_out": cas_out,
        "q_flux_W_m2": q_flux,
    }


def parse_fluent_transcript(log_path: str) -> Dict[str, float]:
    """Parse key engineering metrics from a Fluent stdout/transcript log."""
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        txt = f.read()

    def _find_after(header_pat: str, zone_name: str):
        m = re.search(
            header_pat + r"[^>]*?\b" + re.escape(zone_name) + r"\s+([-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?)",
            txt,
            re.S | re.I,
        )
        return float(m.group(1)) if m else float("nan")

    p_in = _find_after(r"Area-Weighted Average\s+Static Pressure", "inlet")
    p_out = _find_after(r"Area-Weighted Average\s+Static Pressure", "outlet")
    t_max_k = _find_after(r"Maximum of Facet Values\s+Static Temperature", "top_heat_wall")
    t_min_k = _find_after(r"Minimum of Facet Values\s+Static Temperature", "top_heat_wall")
    t_mean_k = _find_after(r"Area-Weighted Average\s+Static Temperature", "top_heat_wall")
    t_out_k = _find_after(r"Mass-Weighted Average\s+Static Temperature", "outlet")

    # Heat transfer fluxes
    q_top = _find_after(r"Total Heat Transfer Rate", "top_heat_wall")
    q_bot = _find_after(r"Total Heat Transfer Rate", "bottom_amb_wall")
    q_net = _find_after(r"Total Heat Transfer Rate", "Net")

    return {
        "P_in_Pa": p_in,
        "P_out_Pa": p_out,
        "dP_Pa": p_in - p_out,
        "T_max_C": t_max_k - 273.15,
        "T_min_C": t_min_k - 273.15,
        "T_mean_C": t_mean_k - 273.15,
        "dT_max_C": t_max_k - t_min_k,
        "T_out_C": t_out_k - 273.15,
        "Q_top_W": q_top,
        "Q_bot_W": q_bot,
        "Q_net_W": q_net,
        "energy_err_pct": abs(q_net) / max(abs(q_top), 1e-9) * 100.0,
    }
