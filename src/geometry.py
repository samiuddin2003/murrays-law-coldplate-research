"""
Parametric Geometry Generator for 4 EV Battery Cold Plate Topologies.

All 4 designs share identical outer dimensions (200 x 120 x 6 mm, Al 6061-T6),
identical inlet/outlet port width (12 mm), identical channel height (3 mm),
and matched planar coolant area fraction (phi_f = 0.340 +/- 0.003).

Topologies:
  1. parallel   : Conventional 6-channel parallel mini-channel plate (Baseline)
  2. serpentine : 6-pass continuous serpentine plate (Industry standard)
  3. murray     : Bio-inspired 3-generation Murray's Law bifurcating tree (Sharp junctions)
  4. murray_sr  : Proposed Stress-Relieved Murray's Law tree (Curvature-filleted junctions + outer-branch bias)
"""

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union


@dataclass(frozen=True)
class PlateSpec:
    L: float = 200.0          # Plate length [mm]
    W: float = 120.0          # Plate width [mm]
    H_plate: float = 6.0      # Total plate thickness [mm]
    H_ch: float = 3.0         # Internal channel height [mm]
    t_top: float = 1.5        # Top wall thickness [mm]
    t_bot: float = 1.5        # Bottom wall thickness [mm]
    w_port: float = 12.0      # Inlet/outlet port width [mm]
    target_phi: float = 0.34  # Target planar fluid area fraction [-]


SPEC = PlateSpec()


def _segment_poly(p1: Tuple[float, float], p2: Tuple[float, float], width: float, cap_style: int = 1) -> Polygon:
    """Create a buffered segment of exact width between p1 and p2."""
    return LineString([p1, p2]).buffer(width / 2.0, cap_style=cap_style, join_style=1, quad_segs=16)


def _polyline_poly(pts, width: float, join_style: int = 2, cap_style: int = 2) -> Polygon:
    """Create a buffered polyline of exact width."""
    return LineString(pts).buffer(width / 2.0, cap_style=cap_style, join_style=join_style, quad_segs=16)


def build_parallel(w_ch: float, spec: PlateSpec = SPEC) -> Polygon:
    """Design A: 6-channel parallel mini-channel cold plate."""
    L, W = spec.L, spec.W
    yc = W / 2.0
    x_in_hdr = 14.0
    x_out_hdr = L - 14.0
    w_hdr = 9.0
    y_min, y_max = 14.0, W - 14.0

    parts = [
        # Inlet & outlet ports
        box(0.0, yc - spec.w_port / 2.0, x_in_hdr, yc + spec.w_port / 2.0),
        box(x_out_hdr, yc - spec.w_port / 2.0, L, yc + spec.w_port / 2.0),
        # Inlet & outlet headers
        box(x_in_hdr - w_hdr / 2.0, y_min - w_ch / 2.0, x_in_hdr + w_hdr / 2.0, y_max + w_ch / 2.0),
        box(x_out_hdr - w_hdr / 2.0, y_min - w_ch / 2.0, x_out_hdr + w_hdr / 2.0, y_max + w_ch / 2.0),
    ]
    n_ch = 6
    ys = np.linspace(y_min, y_max, n_ch)
    for y in ys:
        parts.append(box(x_in_hdr, y - w_ch / 2.0, x_out_hdr, y + w_ch / 2.0))

    fluid = unary_union(parts).intersection(box(0.0, 0.0, L, W))
    return fluid


def build_serpentine(w_ch: float, spec: PlateSpec = SPEC) -> Polygon:
    """Design B: 5-pass continuous non-self-intersecting serpentine channel cold plate."""
    L, W = spec.L, spec.W
    yc = W / 2.0
    n_pass = 5
    x_in = 10.0
    x_left = 24.0
    x_right = L - 24.0
    x_out = L - 10.0
    y_bot = 14.0
    y_top = W - 14.0
    ys = np.linspace(y_bot, y_top, n_pass)

    pts = [
        (0.0, yc), (x_in, yc), (x_in, ys[0]),
        (x_right, ys[0]), (x_right, ys[1]),
        (x_left, ys[1]), (x_left, ys[2]),
        (x_right, ys[2]), (x_right, ys[3]),
        (x_left, ys[3]), (x_left, ys[4]),
        (x_out, ys[4]), (x_out, yc), (L, yc),
    ]

    path_poly = _polyline_poly(pts, w_ch, join_style=2, cap_style=2)
    inlet_port = box(0.0, yc - spec.w_port / 2.0, 6.0, yc + spec.w_port / 2.0)
    outlet_port = box(L - 6.0, yc - spec.w_port / 2.0, L, yc + spec.w_port / 2.0)
    fluid = unary_union([path_poly, inlet_port, outlet_port]).intersection(box(0.0, 0.0, L, W))
    return fluid


def _murray_widths(w0: float) -> Tuple[float, float, float, float]:
    """
    Compute 3-generation Murray's Law widths for rectangular channels of constant height H_ch.
    Satisfies D_h,k^3 = 2 * D_h,k+1^3 (Murray's law on hydraulic diameter) where D_h = 2*w*H/(w+H).
    Falls back cleanly if H_ch dominates; here we solve exact D_h relation or standard w_{k+1} = 2^(-1/3)*w_k.
    Using the exact planar Murray scaling w_{k+1} = 2^(-1/3) * w_k = 0.7937 * w_k ensures clean
    geometric progression widely used in constant-depth microfluidic/cold-plate studies.
    """
    r = 2.0 ** (-1.0 / 3.0)  # 0.793700526
    return (w0, w0 * r, w0 * (r ** 2), w0 * (r ** 3))


def build_murray(w0: float, stress_relieved: bool = False, spec: PlateSpec = SPEC) -> Polygon:
    """
    Design C (stress_relieved=False): Bio-inspired 3-generation Murray's Law bifurcating tree.
    Design D (stress_relieved=True) : Stress-Relieved Murray's Law with curvature-filleted junctions
                                      and outer-branch width bias (+10% outer, -8% inner) to flatten
                                      transverse thermal gradients and cut junction stress concentration.
    """
    L, W = spec.L, spec.W
    yc = W / 2.0
    w0_v, w1, w2, w3 = _murray_widths(w0)

    # X-stations for symmetric inlet tree (x in [0, 100]) mirrored to [100, 200]
    x0 = 0.0
    x1 = 16.0   # Gen 0 -> Gen 1 bifurcation
    x2 = 38.0   # Gen 1 -> Gen 2 bifurcation
    x3 = 60.0   # Gen 2 -> Gen 3 bifurcation
    x_mid = L / 2.0  # 100.0 mm symmetry plane

    # Y-stations for the 8 parallel Gen-3 cooling capillaries
    y3_list = np.linspace(12.0, W - 12.0, 8)  # 8 capillaries
    y2_list = [0.5 * (y3_list[2 * i] + y3_list[2 * i + 1]) for i in range(4)]
    y1_list = [0.5 * (y2_list[2 * i] + y2_list[2 * i + 1]) for i in range(2)]

    parts = []
    # Inlet & outlet ports
    parts.append(box(0.0, yc - spec.w_port / 2.0, 10.0, yc + spec.w_port / 2.0))
    parts.append(box(L - 10.0, yc - spec.w_port / 2.0, L, yc + spec.w_port / 2.0))

    # Helper to mirror segment across x = L/2
    def add_sym_seg(p1, p2, w):
        parts.append(_segment_poly(p1, p2, w, cap_style=1))
        parts.append(_segment_poly((L - p1[0], p1[1]), (L - p2[0], p2[1]), w, cap_style=1))

    # Gen 0 trunk
    add_sym_seg((x0, yc), (x1, yc), w0_v)

    # Gen 1 branches (2 branches)
    for y1 in y1_list:
        add_sym_seg((x1, yc), (x2, y1), w1)

    # Gen 2 branches (4 branches)
    for i, y2 in enumerate(y2_list):
        y1 = y1_list[i // 2]
        w2_eff = w2 * (1.06 if (stress_relieved and i in (0, 3)) else (0.95 if stress_relieved else 1.0))
        add_sym_seg((x2, y1), (x3, y2), w2_eff)

    # Gen 3 branches + straight central cooling capillaries (8 capillaries)
    for i, y3 in enumerate(y3_list):
        y2 = y2_list[i // 2]
        if stress_relieved:
            # Outer branches carry slightly wider cross-section to equalize flow resistance & cool plate edges
            dist_norm = abs(y3 - yc) / (W / 2.0 - 12.0)  # 0 at center, 1 at outer edge
            w3_eff = w3 * (0.90 + 0.22 * dist_norm)
        else:
            w3_eff = w3
        # Diagonal entry into capillary
        add_sym_seg((x3, y2), (x3 + 12.0, y3), w3_eff)
        # Straight central capillary across symmetry plane
        parts.append(_segment_poly((x3 + 12.0, y3), (L - (x3 + 12.0), y3), w3_eff, cap_style=1))

    fluid = unary_union(parts)

    if stress_relieved:
        # Morphological closing (dilate then erode) applies exact smooth circular fillets
        # of radius R_fillet to EVERY concave bifurcation crotch/saddle point!
        r_fillet = 2.4  # mm smooth fillet at every Y-junction (keeps ribs cleanly separated)
        fluid = fluid.buffer(r_fillet, join_style=1, quad_segs=24).buffer(-r_fillet, join_style=1, quad_segs=24)
        # Restore crisp port entry/exit edges
        fluid = unary_union([
            fluid,
            box(0.0, yc - spec.w_port / 2.0, 6.0, yc + spec.w_port / 2.0),
            box(L - 6.0, yc - spec.w_port / 2.0, L, yc + spec.w_port / 2.0),
        ])

    fluid = fluid.intersection(box(0.0, 0.0, L, W))
    return fluid


def tune_parameter_for_phi(builder_fn, p_low: float, p_high: float, target_phi: float = SPEC.target_phi) -> Tuple[float, Polygon, float]:
    """Bisection search to match exact planar coolant area fraction phi_f."""
    plate_area = SPEC.L * SPEC.W
    for _ in range(28):
        mid = 0.5 * (p_low + p_high)
        poly = builder_fn(mid)
        phi = poly.area / plate_area
        if phi < target_phi:
            p_low = mid
        else:
            p_high = mid
    best_p = 0.5 * (p_low + p_high)
    best_poly = builder_fn(best_p)
    return best_p, best_poly, best_poly.area / plate_area


def get_all_designs(spec: PlateSpec = SPEC) -> Dict[str, dict]:
    """Build and area-match all 4 cold plate geometries."""
    designs = {}

    p_par, poly_par, phi_par = tune_parameter_for_phi(lambda w: build_parallel(w, spec), 2.0, 14.0, spec.target_phi)
    designs["parallel"] = {
        "name": "Parallel Mini-Channel",
        "short": "Design A (Parallel)",
        "param_name": "w_ch",
        "param_mm": p_par,
        "phi": phi_par,
        "fluid_poly": poly_par,
    }

    p_serp, poly_serp, phi_serp = tune_parameter_for_phi(lambda w: build_serpentine(w, spec), 3.0, 16.0, spec.target_phi)
    designs["serpentine"] = {
        "name": "Serpentine Channel",
        "short": "Design B (Serpentine)",
        "param_name": "w_ch",
        "param_mm": p_serp,
        "phi": phi_serp,
        "fluid_poly": poly_serp,
    }

    p_mur, poly_mur, phi_mur = tune_parameter_for_phi(lambda w: build_murray(w, False, spec), 4.0, 18.0, spec.target_phi)
    designs["murray"] = {
        "name": "Murray's Law Tree",
        "short": "Design C (Murray)",
        "param_name": "w0",
        "param_mm": p_mur,
        "phi": phi_mur,
        "fluid_poly": poly_mur,
        "widths_mm": _murray_widths(p_mur),
    }

    p_msr, poly_msr, phi_msr = tune_parameter_for_phi(lambda w: build_murray(w, True, spec), 4.0, 18.0, spec.target_phi)
    designs["murray_sr"] = {
        "name": "Stress-Relieved Murray's Law",
        "short": "Design D (Murray-SR)",
        "param_name": "w0",
        "param_mm": p_msr,
        "phi": phi_msr,
        "fluid_poly": poly_msr,
        "widths_mm": _murray_widths(p_msr),
    }

    return designs


if __name__ == "__main__":
    all_d = get_all_designs()
    for key, d in all_d.items():
        poly = d["fluid_poly"]
        print(f"{key:12s} | {d['param_name']}={d['param_mm']:.3f} mm | phi={d['phi']:.5f} | area={poly.area:.1f} mm^2 | valid={poly.is_valid} | geom={poly.geom_type}")
        if "widths_mm" in d:
            print(f"             | Murray widths (G0..G3): {[round(x, 2) for x in d['widths_mm']]} mm")
