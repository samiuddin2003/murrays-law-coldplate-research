"""
Export 3D Parametric CAD Models (.STEP and .STL) for all 4 EV Battery Cold Plates
using CadQuery directly from the exact Shapely channel topologies in src/geometry.py.

Each plate is 200 x 120 x 6 mm (Al 6061-T6):
  - Machined base plate: z in [0, 4.5] mm with 3.0 mm deep internal coolant channels (z in [1.5, 4.5] mm)
  - 4x M6 mounting bolt through-holes at corners: (7, 7), (193, 7), (7, 113), (193, 113) mm
  - Exports:
      cad/<design>_machined_base.step & .stl  (open-channel view for inspection/slicing)
      cad/<design>_full_assembly.step         (complete 6 mm brazed plate with top cover)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cadquery as cq
from shapely.geometry import Polygon

from src.geometry import SPEC, get_all_designs


BOLT_CENTERS = [
    (7.0, 7.0),
    (SPEC.L - 7.0, 7.0),
    (7.0, SPEC.W - 7.0),
    (SPEC.L - 7.0, SPEC.W - 7.0),
]
BOLT_DIAM = 6.4  # M6 clearance hole [mm]


def _poly_to_cq_solid(poly: Polygon, z0: float, height: float) -> cq.Workplane:
    """Convert a Shapely Polygon (with optional interior holes) into a CadQuery extruded solid."""
    # Simplify slightly (0.05 mm tolerance) so B-rep STEP stays crisp and fast
    p = poly.simplify(0.05, preserve_topology=True)
    ext_pts = list(p.exterior.coords)[:-1]
    wp = cq.Workplane("XY").workplane(offset=z0).polyline(ext_pts).close()
    solid = wp.extrude(height)

    for interior in p.interiors:
        hole_pts = list(interior.coords)[:-1]
        hole_solid = cq.Workplane("XY").workplane(offset=z0).polyline(hole_pts).close().extrude(height)
        solid = solid.cut(hole_solid)
    return solid


def export_all_cad(out_dir: str = "cad"):
    os.makedirs(out_dir, exist_ok=True)
    designs = get_all_designs()

    for key, info in designs.items():
        print(f"Building 3D CAD for {key} ({info['name']})...")
        fluid_poly: Polygon = info["fluid_poly"]

        # 1. Outer solid block for machined base (z = 0 to t_bot + H_ch = 4.5 mm)
        base_h = SPEC.t_bot + SPEC.H_ch
        base = (
            cq.Workplane("XY")
            .box(SPEC.L, SPEC.W, base_h, centered=(False, False, False))
        )

        # 2. Fluid channel cavity solid (z = t_bot = 1.5 mm, height = H_ch = 3.0 mm)
        cavity = _poly_to_cq_solid(fluid_poly, z0=SPEC.t_bot, height=SPEC.H_ch + 0.05)

        # 3. Cut channel cavity from base
        machined_base = base.cut(cavity)

        # 4. Drill 4x M6 corner mounting bolt holes
        for bx, by in BOLT_CENTERS:
            bolt_cyl = (
                cq.Workplane("XY")
                .center(bx, by)
                .circle(BOLT_DIAM / 2.0)
                .extrude(SPEC.H_plate + 1.0)
            )
            machined_base = machined_base.cut(bolt_cyl)

        # Export machined base (shows internal channels clearly!)
        step_base = os.path.join(out_dir, f"{key}_machined_base.step")
        stl_base = os.path.join(out_dir, f"{key}_machined_base.stl")
        cq.exporters.export(machined_base, step_base)
        cq.exporters.export(machined_base, stl_base, tolerance=0.05, angularTolerance=0.1)

        # 5. Add 1.5 mm top cover plate for full brazed assembly
        cover = (
            cq.Workplane("XY")
            .workplane(offset=base_h)
            .box(SPEC.L, SPEC.W, SPEC.t_top, centered=(False, False, False))
        )
        full_plate = machined_base.union(cover)
        for bx, by in BOLT_CENTERS:
            bolt_cyl = (
                cq.Workplane("XY")
                .center(bx, by)
                .circle(BOLT_DIAM / 2.0)
                .extrude(SPEC.H_plate + 1.0)
            )
            full_plate = full_plate.cut(bolt_cyl)

        step_full = os.path.join(out_dir, f"{key}_full_assembly.step")
        cq.exporters.export(full_plate, step_full)

        print(f"  -> Exported {step_base}, {stl_base}, {step_full}")


if __name__ == "__main__":
    export_all_cad()
