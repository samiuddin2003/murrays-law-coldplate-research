"""
3D Conformal Prismatic Mesh Generator for ANSYS Fluent (3D CHT) + ANSYS MAPDL (3D Thermal Stress).

Generates exact 3-layer extruded 3D prism (WEDGE6 for Fluent, quadratic SOLID186 15-node wedge for MAPDL)
meshes directly from the exact Shapely geometries in src/geometry.py:
  - Bottom solid wall : z in [0.0, 1.5] mm  (Al 6061-T6)
  - Channel layer     : z in [1.5, 4.5] mm  (Fluid 50/50 Water-EG inside channels, Solid Al 6061-T6 in ribs)
  - Top solid cover   : z in [4.5, 6.0] mm  (Al 6061-T6)
  - 4x M6 corner bolt through-holes (D = 6.4 mm) cleanly removed through all layers.

Outputs in ansys_3d/meshes/<design>_<level>/:
  - <design>_<level>.msh           : Native ANSYS Fluent 3D conformal CHT ASCII mesh (SI meters)
  - <design>_<level>_solid.cdb     : Native ANSYS MAPDL quadratic SOLID186 3D solid mesh (SI meters)
  - <design>_<level>_meta.json     : Mesh statistics, node/cell counts, boundary area checks
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gmsh
import numpy as np
from shapely import contains_xy
from shapely.geometry import Polygon

from src.geometry import SPEC, get_all_designs


BOLT_CENTERS_M = [
    (0.007, 0.007),
    (SPEC.L * 1e-3 - 0.007, 0.007),
    (0.007, SPEC.W * 1e-3 - 0.007),
    (SPEC.L * 1e-3 - 0.007, SPEC.W * 1e-3 - 0.007),
]
BOLT_RADIUS_M = 0.0032  # M6 clearance hole radius = 3.2 mm

MESH_LEVELS = {
    "coarse": {"lc_global": 0.0044, "lc_channel": 0.0022, "nz_bot": 2, "nz_ch": 6, "nz_top": 2},
    "medium": {"lc_global": 0.0030, "lc_channel": 0.00145, "nz_bot": 3, "nz_ch": 8, "nz_top": 3},
    "fine":   {"lc_global": 0.0021, "lc_channel": 0.00105, "nz_bot": 4, "nz_ch": 10, "nz_top": 4},
}


def _add_polygon_to_occ(poly: Polygon, scale: float = 1e-3) -> int:
    p = poly.simplify(0.08, preserve_topology=True)

    def make_loop(coords):
        pts = [gmsh.model.occ.addPoint(x * scale, y * scale, 0.0) for x, y in coords[:-1]]
        lines = [gmsh.model.occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
        return gmsh.model.occ.addCurveLoop(lines)

    ext_loop = make_loop(list(p.exterior.coords))
    hole_loops = [make_loop(list(ring.coords)) for ring in p.interiors]
    return gmsh.model.occ.addPlaneSurface([ext_loop] + hole_loops)


def build_2d_footprint_mesh(fluid_poly: Polygon, lc_global: float, lc_channel: float):
    """Build conforming 2D triangular footprint mesh with positively oriented triangles."""
    L_m = SPEC.L * 1e-3
    W_m = SPEC.W * 1e-3

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("coldplate_3d_base")
    try:
        plate_tag = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, L_m, W_m)
        bolt_tags = [
            (2, gmsh.model.occ.addDisk(bx, by, 0.0, BOLT_RADIUS_M, BOLT_RADIUS_M))
            for bx, by in BOLT_CENTERS_M
        ]
        plate_with_holes, _ = gmsh.model.occ.cut([(2, plate_tag)], bolt_tags, removeObject=True, removeTool=True)
        fluid_surf = _add_polygon_to_occ(fluid_poly, scale=1e-3)
        gmsh.model.occ.fragment(plate_with_holes, [(2, fluid_surf)])
        gmsh.model.occ.synchronize()

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", lc_channel * 0.7)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", lc_global)

        curves = gmsh.model.getEntities(1)
        curve_tags = [c[1] for c in curves]
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", curve_tags)
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 80)

        f_thresh = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", lc_channel)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", lc_global)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", 0.0015)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMax", 0.0070)
        gmsh.model.mesh.field.setAsBackgroundMesh(f_thresh)

        gmsh.model.mesh.generate(2)

        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        node_map = {int(tag): idx for idx, tag in enumerate(node_tags)}
        pts_2d = node_coords.reshape(-1, 3)[:, :2].copy()  # (n_pts, 2)

        elem_types, _, elem_node_tags = gmsh.model.mesh.getElements(2)
        tris_list = []
        for etype, enodes in zip(elem_types, elem_node_tags):
            if etype == 2:
                arr = np.array([node_map[int(t)] for t in enodes], dtype=np.int32).reshape(-1, 3)
                tris_list.append(arr)
        tris = np.vstack(tris_list)
    finally:
        gmsh.finalize()

    # Keep only nodes referenced by triangles and compact indices
    used = np.unique(tris)
    remap = np.full(len(pts_2d), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    pts_2d = pts_2d[used]
    tris = remap[tris]

    # Enforce positive CCW orientation (z-normal > 0) for every 2D triangle
    v0 = pts_2d[tris[:, 1]] - pts_2d[tris[:, 0]]
    v1 = pts_2d[tris[:, 2]] - pts_2d[tris[:, 0]]
    cross = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    flip = cross < 0.0
    if np.any(flip):
        tris[flip, 1], tris[flip, 2] = tris[flip, 2].copy(), tris[flip, 1].copy()

    # Classify each triangle centroid as fluid vs solid
    cx_mm = np.mean(pts_2d[tris, 0], axis=1) * 1e3
    cy_mm = np.mean(pts_2d[tris, 1], axis=1) * 1e3
    is_fluid_tri = contains_xy(fluid_poly, cx_mm, cy_mm).astype(bool)

    return pts_2d, tris, is_fluid_tri


def make_z_levels(nz_bot: int, nz_ch: int, nz_top: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create z coordinates [m] with cosine wall-clustering inside the 3 mm fluid channel
    for crisp 3D Poiseuille velocity & thermal boundary layer resolution.
    Returns (z_coords, layer_kind) where layer_kind[k] in {'bot', 'ch', 'top'}.
    """
    t_bot = SPEC.t_bot * 1e-3
    H_ch = SPEC.H_ch * 1e-3
    t_top = SPEC.t_top * 1e-3

    z_bot = np.linspace(0.0, t_bot, nz_bot + 1)
    # Cosine-clustered points in [0, 1] -> denser near z=t_bot and z=t_bot+H_ch
    s = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, nz_ch + 1)))
    # Blend 65% cosine + 35% uniform so core cells aren't overly stretched
    s_blend = 0.65 * s + 0.35 * np.linspace(0.0, 1.0, nz_ch + 1)
    z_ch = t_bot + H_ch * s_blend
    z_top = np.linspace(t_bot + H_ch, t_bot + H_ch + t_top, nz_top + 1)

    z_coords = np.concatenate([z_bot[:-1], z_ch[:-1], z_top])
    layer_kind = np.array(["bot"] * nz_bot + ["ch"] * nz_ch + ["top"] * nz_top)
    return z_coords, layer_kind


def write_fluent_msh(
    out_path: str,
    pts_2d: np.ndarray,
    tris: np.ndarray,
    is_fluid_tri: np.ndarray,
    z_coords: np.ndarray,
    layer_kind: np.ndarray,
) -> Dict[str, object]:
    """
    Build 3D conformal WEDGE6 mesh and write native ANSYS Fluent ASCII .msh file.
    Every face normal satisfies Fluent's strict right-hand rule: c0 -> c1 (or outward if c1 == 0).
    """
    L_m = SPEC.L * 1e-3
    n_pts_2d = len(pts_2d)
    n_tris = len(tris)
    nz = len(layer_kind)

    # 1. 3D Nodes: node_id(k, p) = k * n_pts_2d + p + 1  (1-based!)
    n_nodes_3d = (nz + 1) * n_pts_2d
    nodes_3d = np.empty((n_nodes_3d, 3), dtype=np.float64)
    for k, zv in enumerate(z_coords):
        sl = slice(k * n_pts_2d, (k + 1) * n_pts_2d)
        nodes_3d[sl, :2] = pts_2d
        nodes_3d[sl, 2] = zv

    # 2. 3D Cells:
    #    Fluid cells first: cell_id in [1, n_fluid_cells] (Zone 2)
    #    Solid cells next : cell_id in [n_fluid_cells + 1, n_total_cells] (Zone 3)
    cell_id = np.zeros((nz, n_tris), dtype=np.int32)
    cell_is_fluid = np.zeros((nz, n_tris), dtype=bool)
    for k in range(nz):
        if layer_kind[k] == "ch":
            cell_is_fluid[k, :] = is_fluid_tri

    n_fluid_cells = int(np.sum(cell_is_fluid))
    n_solid_cells = int(nz * n_tris - n_fluid_cells)
    n_total_cells = n_fluid_cells + n_solid_cells

    fluid_idx = np.argwhere(cell_is_fluid)
    solid_idx = np.argwhere(~cell_is_fluid)
    cell_id[fluid_idx[:, 0], fluid_idx[:, 1]] = np.arange(1, n_fluid_cells + 1, dtype=np.int32)
    cell_id[solid_idx[:, 0], solid_idx[:, 1]] = np.arange(n_fluid_cells + 1, n_total_cells + 1, dtype=np.int32)

    # 3. Build 2D edge adjacency: edge (min(a,b), max(a,b)) -> list of (tri_idx, a_oriented, b_oriented)
    #    In CCW triangle (v0, v1, v2), directed edge a->b has outward normal to the RIGHT (away from tri interior).
    edge_map: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
    for t_idx in range(n_tris):
        v0, v1, v2 = int(tris[t_idx, 0]), int(tris[t_idx, 1]), int(tris[t_idx, 2])
        for a, b in ((v0, v1), (v1, v2), (v2, v0)):
            key = (a, b) if a < b else (b, a)
            edge_map.setdefault(key, []).append((t_idx, a, b))

    # Face buckets: each entry is tuple (nodes_tuple_1based, c0, c1)
    # Right-hand rule normal of nodes_tuple points FROM c0 INTO c1 (or outward if c1 == 0).
    interior_fluid: List[Tuple[Tuple[int, ...], int, int]] = []
    interior_solid: List[Tuple[Tuple[int, ...], int, int]] = []
    wall_fluid_solid: List[Tuple[Tuple[int, ...], int, int]] = []
    bc_inlet: List[Tuple[Tuple[int, ...], int, int]] = []
    bc_outlet: List[Tuple[Tuple[int, ...], int, int]] = []
    bc_top_heat: List[Tuple[Tuple[int, ...], int, int]] = []
    bc_bot_amb: List[Tuple[Tuple[int, ...], int, int]] = []
    bc_side_walls: List[Tuple[Tuple[int, ...], int, int]] = []
    bc_bolt_holes: List[Tuple[Tuple[int, ...], int, int]] = []

    # 4. Horizontal triangular faces at z-planes k = 0 .. nz
    #    For CCW triangle (v0, v1, v2), RHR normal points in +z direction!
    #    So at interior plane k (between layer k-1 below and layer k above):
    #      - (v0, v1, v2) has normal +z -> points from c_below (k-1) to c_above (k).
    #      - If one is fluid and one is solid, orient so c0 = fluid, c1 = solid!
    for t_idx in range(n_tris):
        v0, v1, v2 = int(tris[t_idx, 0]), int(tris[t_idx, 1]), int(tris[t_idx, 2])

        # Bottom boundary k = 0: outward normal is -z -> reverse winding (v0, v2, v1)
        n0, n1, n2 = v0 + 1, v2 + 1, v1 + 1
        bc_bot_amb.append(((n0, n1, n2), int(cell_id[0, t_idx]), 0))

        # Top boundary k = nz: outward normal is +z -> CCW winding (v0, v1, v2)
        off = nz * n_pts_2d
        bc_top_heat.append(((off + v0 + 1, off + v1 + 1, off + v2 + 1), int(cell_id[nz - 1, t_idx]), 0))

        # Interior horizontal planes k = 1 .. nz - 1
        for k in range(1, nz):
            off = k * n_pts_2d
            c_below = int(cell_id[k - 1, t_idx])
            c_above = int(cell_id[k, t_idx])
            f_below = bool(cell_is_fluid[k - 1, t_idx])
            f_above = bool(cell_is_fluid[k, t_idx])
            if f_below and f_above:
                interior_fluid.append(((off + v0 + 1, off + v1 + 1, off + v2 + 1), c_below, c_above))
            elif (not f_below) and (not f_above):
                interior_solid.append(((off + v0 + 1, off + v1 + 1, off + v2 + 1), c_below, c_above))
            elif f_below and (not f_above):
                # Normal +z points from fluid (below) to solid (above) -> c0=fluid, c1=solid
                wall_fluid_solid.append(((off + v0 + 1, off + v1 + 1, off + v2 + 1), c_below, c_above))
            else:
                # f_above and not f_below -> reverse winding (-z) so normal points from fluid (above) to solid (below)
                wall_fluid_solid.append(((off + v0 + 1, off + v2 + 1, off + v1 + 1), c_above, c_below))

    # 5. Vertical quadrilateral faces along every 2D edge for each layer k = 0 .. nz - 1
    #    If triangle T has CCW directed edge a -> b, then the quad (a_bot, b_bot, b_top, a_top)
    #    has RHR normal = (b - a) x (+z), which points OUTWARD from triangle T!
    tol = 2.0e-4
    for _, adj in edge_map.items():
        if len(adj) == 2:
            (t0, a0, b0), (t1, _, _) = adj
            # Quad (a0_bot, b0_bot, b0_top, a0_top) has normal pointing from t0 -> t1
            for k in range(nz):
                off0 = k * n_pts_2d
                off1 = (k + 1) * n_pts_2d
                c0 = int(cell_id[k, t0])
                c1 = int(cell_id[k, t1])
                f0 = bool(cell_is_fluid[k, t0])
                f1 = bool(cell_is_fluid[k, t1])
                if f0 and f1:
                    interior_fluid.append(((off0 + a0 + 1, off0 + b0 + 1, off1 + b0 + 1, off1 + a0 + 1), c0, c1))
                elif (not f0) and (not f1):
                    interior_solid.append(((off0 + a0 + 1, off0 + b0 + 1, off1 + b0 + 1, off1 + a0 + 1), c0, c1))
                elif f0 and (not f1):
                    wall_fluid_solid.append(((off0 + a0 + 1, off0 + b0 + 1, off1 + b0 + 1, off1 + a0 + 1), c0, c1))
                else:
                    # f1 and not f0 -> flip quad so normal points from t1 (fluid) -> t0 (solid)
                    wall_fluid_solid.append(((off0 + b0 + 1, off0 + a0 + 1, off1 + a0 + 1, off1 + b0 + 1), c1, c0))
        elif len(adj) == 1:
            (t0, a0, b0) = adj[0]
            mx = 0.5 * (pts_2d[a0, 0] + pts_2d[b0, 0])
            my = 0.5 * (pts_2d[a0, 1] + pts_2d[b0, 1])

            # Check if edge lies on one of the 4 M6 bolt holes
            is_bolt = False
            for bx, by in BOLT_CENTERS_M:
                if abs(np.hypot(mx - bx, my - by) - BOLT_RADIUS_M) < 2.5e-4:
                    is_bolt = True
                    break

            for k in range(nz):
                off0 = k * n_pts_2d
                off1 = (k + 1) * n_pts_2d
                c0 = int(cell_id[k, t0])
                f0 = bool(cell_is_fluid[k, t0])
                quad = (off0 + a0 + 1, off0 + b0 + 1, off1 + b0 + 1, off1 + a0 + 1)
                if f0 and mx < tol:
                    bc_inlet.append((quad, c0, 0))
                elif f0 and abs(mx - L_m) < tol:
                    bc_outlet.append((quad, c0, 0))
                elif is_bolt:
                    bc_bolt_holes.append((quad, c0, 0))
                else:
                    bc_side_walls.append((quad, c0, 0))
        else:
            raise RuntimeError(f"Non-manifold 2D edge with {len(adj)} adjacent triangles!")

    # Compute exact top wall area and inlet area for verification
    def _tri_area(v0, v1, v2):
        return 0.5 * abs((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v2[0] - v0[0]) * (v1[1] - v0[1]))

    top_area_m2 = float(sum(_tri_area(pts_2d[t[0]], pts_2d[t[1]], pts_2d[t[2]]) for t in tris))
    inlet_area_m2 = 0.0
    for quad, _, _ in bc_inlet:
        p0, p1, p2 = nodes_3d[quad[0] - 1], nodes_3d[quad[1] - 1], nodes_3d[quad[2] - 1]
        inlet_area_m2 += float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))

    # 6. Write Fluent ASCII .msh file
    face_zones = [
        (10, "interior", "interior_fluid", 2, 0, interior_fluid),
        (11, "interior", "interior_solid", 2, 0, interior_solid),
        (12, "wall", "wall_fluid_solid", 3, 0, wall_fluid_solid),
        (20, "mass-flow-inlet", "inlet", 20, 4, bc_inlet),
        (21, "pressure-outlet", "outlet", 5, 4, bc_outlet),
        (22, "wall", "top_heat_wall", 3, 3, bc_top_heat),
        (23, "wall", "bottom_amb_wall", 3, 3, bc_bot_amb),
        (24, "wall", "side_walls", 3, 4, bc_side_walls),
        (25, "wall", "bolt_holes", 3, 4, bc_bolt_holes),
    ]
    total_faces = sum(len(fz[5]) for fz in face_zones)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="ascii") as f:
        f.write('(0 "ANSYS Fluent 3D Conformal CHT Cold Plate Mesh")\n')
        f.write("(2 3)\n")

        # Nodes
        f.write(f"(10 (0 1 {n_nodes_3d:x} 0 3))\n")
        f.write(f"(10 (1 1 {n_nodes_3d:x} 1 3)(\n")
        for x, y, z in nodes_3d:
            f.write(f"{x:.8e} {y:.8e} {z:.8e}\n")
        f.write("))\n")

        # Cells (type = 1 = active for BOTH fluid and solid; solid vs fluid is set in section 45)
        f.write(f"(12 (0 1 {n_total_cells:x} 0))\n")
        f.write(f"(12 (2 1 {n_fluid_cells:x} 1 6))\n")
        f.write(f"(12 (3 {n_fluid_cells + 1:x} {n_total_cells:x} 1 6))\n")

        # Faces
        f.write(f"(13 (0 1 {total_faces:x} 0))\n")
        cursor = 1
        for zid, _, _, bc_type, face_type, flist in face_zones:
            if not flist:
                continue
            f_end = cursor + len(flist) - 1
            f.write(f"(13 ({zid:x} {cursor:x} {f_end:x} {bc_type:x} {face_type:x})(\n")
            if face_type == 0:
                for nds, c0, c1 in flist:
                    nds_hex = " ".join(f"{n:x}" for n in reversed(nds))
                    f.write(f"{len(nds):x} {nds_hex} {c0:x} {c1:x}\n")
            else:
                for nds, c0, c1 in flist:
                    nds_hex = " ".join(f"{n:x}" for n in reversed(nds))
                    f.write(f"{nds_hex} {c0:x} {c1:x}\n")
            f.write("))\n")
            cursor = f_end + 1

        # Zone names
        f.write("(45 (2 fluid fluid_coolant)())\n")
        f.write("(45 (3 solid solid_al6061)())\n")
        for zid, ztype, zname, _, _, flist in face_zones:
            if flist:
                f.write(f"(45 ({zid} {ztype} {zname})())\n")

    return {
        "n_nodes_3d": n_nodes_3d,
        "n_fluid_cells": n_fluid_cells,
        "n_solid_cells": n_solid_cells,
        "n_total_cells": n_total_cells,
        "n_faces": total_faces,
        "n_interface_faces": len(wall_fluid_solid),
        "top_area_m2": top_area_m2,
        "inlet_area_m2": inlet_area_m2,
    }


def write_mapdl_solid_cdb(
    out_path: str,
    pts_2d: np.ndarray,
    tris: np.ndarray,
    is_fluid_tri: np.ndarray,
    z_coords: np.ndarray,
    layer_kind: np.ndarray,
) -> Dict[str, object]:
    """
    Write native ANSYS MAPDL 3D Solid Mesh (.cdb / APDL input) using linear-geometry,
    quadratic-displacement SOLID186 (15-node degenerate prism) elements for Al 6061-T6,
    with named nodal component BOLT_NODES on the 4 M6 corner bolt-hole walls.
    """
    n_pts_2d = len(pts_2d)
    n_tris = len(tris)
    nz = len(layer_kind)

    # Collect solid wedges: list of 6 corner node coords/ids (0-based in full 3D grid)
    # First build corner nodes used by solid elements
    solid_wedges_raw = []
    for k in range(nz):
        is_ch = (layer_kind[k] == "ch")
        off0 = k * n_pts_2d
        off1 = (k + 1) * n_pts_2d
        for t_idx in range(n_tris):
            if is_ch and is_fluid_tri[t_idx]:
                continue
            v0, v1, v2 = int(tris[t_idx, 0]), int(tris[t_idx, 1]), int(tris[t_idx, 2])
            solid_wedges_raw.append((
                off0 + v0, off0 + v1, off0 + v2,
                off1 + v0, off1 + v1, off1 + v2,
            ))

    # Build full 3D corner coordinates array
    all_corner_xyz = np.empty(((nz + 1) * n_pts_2d, 3), dtype=np.float64)
    for k, zv in enumerate(z_coords):
        sl = slice(k * n_pts_2d, (k + 1) * n_pts_2d)
        all_corner_xyz[sl, :2] = pts_2d
        all_corner_xyz[sl, 2] = zv

    # Compact corner nodes referenced by solid wedges
    w_arr = np.array(solid_wedges_raw, dtype=np.int32)
    used_corners = np.unique(w_arr)
    corner_remap = np.full(len(all_corner_xyz), -1, dtype=np.int32)
    corner_remap[used_corners] = np.arange(1, len(used_corners) + 1, dtype=np.int32)  # 1-based!

    nodes_list = [all_corner_xyz[u] for u in used_corners]
    next_nid = len(used_corners) + 1
    mid_cache: Dict[Tuple[int, int], int] = {}

    def get_mid_node(n1: int, n2: int) -> int:
        nonlocal next_nid
        key = (n1, n2) if n1 < n2 else (n2, n1)
        mid = mid_cache.get(key)
        if mid is None:
            mid = next_nid
            next_nid += 1
            mid_cache[key] = mid
            nodes_list.append(0.5 * (nodes_list[n1 - 1] + nodes_list[n2 - 1]))
        return mid

    # ANSYS SOLID186 15-node prism node ordering (degenerate 20-node brick):
    # Corners (8):  I, J, K, K, M, N, O, O
    # Mid-bot (4):  IJ, JK, K, KI   (note: K-K collapsed edge repeats K)
    # Mid-top (4):  MN, NO, O, OM   (note: O-O collapsed edge repeats O)
    # Mid-vert(4):  IM, JN, KO, KO
    elems_20 = []
    for row in w_arr:
        i, j, k, m, n, o = [int(corner_remap[x]) for x in row]
        ij = get_mid_node(i, j)
        jk = get_mid_node(j, k)
        ki = get_mid_node(k, i)
        mn = get_mid_node(m, n)
        no = get_mid_node(n, o)
        om = get_mid_node(o, m)
        im = get_mid_node(i, m)
        jn = get_mid_node(j, n)
        ko = get_mid_node(k, o)
        elems_20.append((i, j, k, k, m, n, o, o, ij, jk, k, ki, mn, no, o, om, im, jn, ko, ko))

    nodes_xyz = np.array(nodes_list, dtype=np.float64)
    n_solid_nodes = len(nodes_xyz)
    n_solid_elems = len(elems_20)

    # Identify bolt-hole cylindrical surface nodes (radius = 3.2 mm around each bolt center)
    bolt_mask = np.zeros(n_solid_nodes, dtype=bool)
    for bx, by in BOLT_CENTERS_M:
        r = np.hypot(nodes_xyz[:, 0] - bx, nodes_xyz[:, 1] - by)
        bolt_mask |= (np.abs(r - BOLT_RADIUS_M) <= 2.0e-4)
    bolt_nids = np.where(bolt_mask)[0] + 1

    # Identify active-zone nodes (excluding 15 mm corner bolt zones: x in [15,185] mm, y in [15,105] mm)
    active_mask = (
        (nodes_xyz[:, 0] >= 0.015) & (nodes_xyz[:, 0] <= SPEC.L * 1e-3 - 0.015) &
        (nodes_xyz[:, 1] >= 0.015) & (nodes_xyz[:, 1] <= SPEC.W * 1e-3 - 0.015)
    )
    active_nids = np.where(active_mask)[0] + 1

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="ascii") as f:
        f.write("/PREP7\n")
        f.write("ET,1,SOLID186\n")
        f.write("TYPE,1\nMAT,1\n")
        # Write nodes in fast NBLOCK format
        f.write(f"NBLOCK,6,SOLID,{n_solid_nodes},{n_solid_nodes}\n")
        f.write("(3i9,6e21.13e3)\n")
        for idx, (x, y, z) in enumerate(nodes_xyz, start=1):
            f.write(f"{idx:9d}{0:9d}{0:9d}{x:21.13e}{y:21.13e}{z:21.13e}\n")
        f.write("N,R5.3,LOC,       -1,\n")

        # Write SOLID186 elements in fast EBLOCK format (2 lines per 20-node element)
        f.write(f"EBLOCK,19,SOLID,{n_solid_elems},{n_solid_elems}\n")
        f.write("(19i9)\n")
        for eid, nds in enumerate(elems_20, start=1):
            # Line 1: mat, type, real, sec, esys, death, solidm, shape, n_nodes, unused, eid, n1..n8 (19 ints)
            line1 = (1, 1, 1, 1, 0, 0, 0, 0, 20, 0, eid) + nds[:8]
            f.write("".join(f"{v:9d}" for v in line1) + "\n")
            # Line 2: n9..n20 (12 ints)
            f.write("".join(f"{v:9d}" for v in nds[8:]) + "\n")
        f.write("-1\n")

        # Write bolt-hole node component using CMBLOCK
        f.write(f"CMBLOCK,BOLT_NODES,NODE,{len(bolt_nids)}\n")
        f.write("(8i10)\n")
        for i in range(0, len(bolt_nids), 8):
            chunk = bolt_nids[i:i + 8]
            f.write("".join(f"{int(v):10d}" for v in chunk) + "\n")

        # Write active-zone node component using CMBLOCK
        f.write(f"CMBLOCK,ACTIVE_NODES,NODE,{len(active_nids)}\n")
        f.write("(8i10)\n")
        for i in range(0, len(active_nids), 8):
            chunk = active_nids[i:i + 8]
            f.write("".join(f"{int(v):10d}" for v in chunk) + "\n")

    # Also save solid nodal coordinates as .npy for fast exact temperature mapping from Fluent
    np.save(out_path.replace("_solid.cdb", "_solid_nodes.npy"), nodes_xyz)

    return {
        "mapdl_solid_nodes": n_solid_nodes,
        "mapdl_solid_elems": n_solid_elems,
        "mapdl_bolt_nodes": int(len(bolt_nids)),
        "mapdl_active_nodes": int(len(active_nids)),
    }


def build_design_mesh(design_key: str, level: str = "medium", out_root: str = "ansys_3d/meshes"):
    t0 = time.time()
    designs = get_all_designs()
    if design_key not in designs:
        raise ValueError(f"Unknown design '{design_key}'. Choose from {list(designs.keys())}")
    cfg = MESH_LEVELS[level]

    dinfo = designs[design_key]
    pts_2d, tris, is_fluid_tri = build_2d_footprint_mesh(
        dinfo["fluid_poly"], lc_global=cfg["lc_global"], lc_channel=cfg["lc_channel"]
    )
    z_coords, layer_kind = make_z_levels(cfg["nz_bot"], cfg["nz_ch"], cfg["nz_top"])

    out_dir = os.path.join(out_root, f"{design_key}_{level}")
    os.makedirs(out_dir, exist_ok=True)
    msh_path = os.path.join(out_dir, f"{design_key}_{level}.msh")
    cdb_path = os.path.join(out_dir, f"{design_key}_{level}_solid.cdb")

    f_meta = write_fluent_msh(msh_path, pts_2d, tris, is_fluid_tri, z_coords, layer_kind)
    # Use 4 quadratic SOLID186 z-layers (1 bot, 2 channel-rib, 1 top = 9 through-thickness quadratic nodes)
    # for fast, exact 3D thermoelastic bending & thermal stress in MAPDL.
    z_fea, lk_fea = make_z_levels(1, 2, 1)
    m_meta = write_mapdl_solid_cdb(cdb_path, pts_2d, tris, is_fluid_tri, z_fea, lk_fea)

    meta = {
        "design": design_key,
        "design_name": dinfo["name"],
        "level": level,
        "config": cfg,
        "n_2d_tris": int(len(tris)),
        "nz_total": int(len(layer_kind)),
        "build_time_s": round(time.time() - t0, 2),
        **f_meta,
        **m_meta,
    }
    meta_path = os.path.join(out_dir, f"{design_key}_{level}_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[{design_key}/{level}] Fluent: {f_meta['n_total_cells']:,} cells "
        f"({f_meta['n_fluid_cells']:,} fluid, {f_meta['n_solid_cells']:,} solid), "
        f"MAPDL SOLID186: {m_meta['mapdl_solid_elems']:,} elems / {m_meta['mapdl_solid_nodes']:,} nodes, "
        f"top_area={f_meta['top_area_m2']*1e4:.3f} cm^2, inlet_area={f_meta['inlet_area_m2']*1e6:.2f} mm^2 "
        f"({meta['build_time_s']}s)",
        flush=True,
    )
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--designs", nargs="+", default=["parallel"])
    parser.add_argument("--levels", nargs="+", default=["coarse", "medium", "fine"])
    args = parser.parse_args()
    for d in args.designs:
        for lv in args.levels:
            build_design_mesh(d, lv)
