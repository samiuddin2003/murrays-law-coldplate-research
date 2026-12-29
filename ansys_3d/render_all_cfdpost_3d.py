"""Batch-render native 3D isometric ANSYS CFD-Post views for all 4 cold plate designs
and assemble a 2x2 publication figure (figures/fig9_ansys_3d_isometric.png).
"""
import sys
from pathlib import Path
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

ROOT = Path(r"E:\Research Papers\murrays-law-coldplate-research")
CFDPOST = Path(r"D:\ANSYS Final\ANSYS Inc\v212\CFD-Post\bin\cfdpost.exe")
OUT_DIR = ROOT / "ansys_3d" / "renders_3d"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CASES = [
    ("parallel",   "Design A: Parallel (6-Channel)",       "parallel_medium_6C_0.030",
     r"$\Delta P = 1540\ \mathrm{Pa}\ \mid\ T_{\max} = 75.2^\circ\mathrm{C}\ \mid\ \sigma_{vM,\mathrm{act}} = 214.5\ \mathrm{MPa}$"),
    ("serpentine", "Design B: 5-Pass Serpentine",          "serpentine_medium_6C_0.030",
     r"$\Delta P = 18{,}585\ \mathrm{Pa}\ \mid\ T_{\max} = 57.4^\circ\mathrm{C}\ \mid\ \sigma_{vM,\mathrm{act}} = 117.9\ \mathrm{MPa}$"),
    ("murray",     "Design C: Murray (Sharp Bifurcation)", "murray_medium_6C_0.030",
     r"$\Delta P = 894\ \mathrm{Pa}\ \mid\ T_{\max} = 80.2^\circ\mathrm{C}\ \mid\ \sigma_{vM,\mathrm{act}} = 119.4\ \mathrm{MPa}$"),
    ("murray_sr",  "Design D: Murray-SR (Proposed)",       "murray_sr_medium_6C_0.030",
     r"$\Delta P = 778\ \mathrm{Pa}\ \mid\ T_{\max} = 80.8^\circ\mathrm{C}\ \mid\ \sigma_{vM,\mathrm{act}} = 120.9\ \mathrm{MPa}$"),
]

CSE_TEMPLATE = """COMMAND FILE:
  CFX Post Version = 21.2
END

> load filename={dat_path}, force_reload=true

CONTOUR:Solid Temp
  Apply Instancing Transform = On
  Colour Map = Rainbow
  Colour Scale = Linear
  Colour Variable = Temperature
  Colour Variable Boundary Values = Conservative
  Contour Range = User Specified
  Domain List = solid_al6061
  Lighting = On
  Location List = bottom_amb_wall, side_walls, bolt_holes
  Max = 354 [K]
  Min = 305 [K]
  Number of Contours = 21
  Transparency = 0.30
  Visibility = On
END

STREAMLINE:Coolant Streamlines
  Apply Instancing Transform = On
  Colour Map = Default Colour Map
  Colour Mode = Use Plot Variable
  Colour Scale = Linear
  Colour Variable = Velocity
  Colour Variable Boundary Values = Conservative
  Domain List = fluid_coolant
  Draw Streams = On
  Lighting = On
  Location List = inlet
  Max = 1.2 [m s^-1]
  Min = 0.0 [m s^-1]
  Number of Samples = 110
  Number of Sides = 8
  Range = User Specified
  Reduction or Max Number = Max Number
  Seed Point Type = Equally Spaced Samples
  Stream Drawing Mode = Tube
  Stream Size = 0.00075
  Streamline Direction = Forward
  Streamline Maximum Segments = 60000
  Streamline Type = 3D Streamline
  Surface Drawing = Smooth Shading
  Transparency = 0.0
  Variable = Velocity
  Variable Boundary Values = Conservative
  Visibility = On
END

VIEW:View 1
  Axis Visibility = true
  Camera Mode = User Specified
  Object Visibility List = /STREAMLINE:Coolant Streamlines, /CONTOUR:Solid Temp
  Projection = Orthographic
  Ruler Visibility = false
  CAMERA:
    Option = Pivot Point and Quaternion
    Pivot Point = 0.10, 0.06, 0.003
    Scale = 9.8
    Pan = 0.02, 0.0
    Rotation Quaternion = 0.34, 0.14, -0.05, 0.93
  END
END

HARDCOPY:
  Antialiasing = On
  Hardcopy Filename = {png_path}
  Hardcopy Format = png
  Hardcopy Tolerance = 0.0001
  Image Height = 1000
  Image Scale = 100
  Image Width = 1600
  Paper Orientation = Landscape
  Paper Size = Letter
  Print Line Width = 1
  Print Quality = High
  Use Screen Size = Off
  White Background = On
END

> print
> quit
"""


def main():
    only = set(sys.argv[1:])  # e.g., ["serpentine"] or ["stitch"]
    rendered = []
    for key, title, run_dir, subtitle in CASES:
        dat_file = ROOT / "ansys_3d" / "runs" / run_dir / "solved_cht.dat.h5"
        png_file = OUT_DIR / f"cfdpost_{key}_3d.png"
        cse_file = OUT_DIR / f"render_{key}.cse"
        should_render = (not only) or (key in only) or (not png_file.exists())
        if "stitch" in only and png_file.exists():
            should_render = False
        if should_render:
            cse_text = CSE_TEMPLATE.format(
                dat_path=dat_file.as_posix(),
                png_path=png_file.as_posix(),
            )
            cse_file.write_text(cse_text, encoding="utf-8")
            print(f"Rendering {key} via ANSYS CFD-Post...")
            res = subprocess.run(
                [str(CFDPOST), "-batch", str(cse_file)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0 or not png_file.exists():
                print(f"FAILED {key}: rc={res.returncode}\n{res.stdout}\n{res.stderr}")
                raise RuntimeError(f"CFD-Post failed for {key}")
            print(f"  -> Saved {png_file.name} ({png_file.stat().st_size // 1024} KB)")
        rendered.append((key, title, subtitle, png_file))

    # ANSYS CFD-Post Rainbow colormap (Blue -> Cyan -> Green -> Yellow -> Red)
    ansys_rainbow = LinearSegmentedColormap.from_list(
        "ansys_rainbow",
        [(0.0, "#0000FF"), (0.25, "#00FFFF"), (0.50, "#00FF00"), (0.75, "#FFFF00"), (1.0, "#FF0000")],
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=300)
    fig.patch.set_facecolor("white")
    labels = ["(a)", "(b)", "(c)", "(d)"]
    for ax, lbl, (key, title, subtitle, png_file) in zip(axes.flat, labels, rendered):
        img = mpimg.imread(str(png_file))
        # Trim excess white margin on the left while preserving Ansys 2021 R2 badge & triad
        h, w = img.shape[:2]
        img_crop = img[int(0.01 * h):int(0.99 * h), int(0.14 * w):int(0.995 * w)]
        ax.imshow(img_crop)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CCCCCC")
            sp.set_linewidth(0.8)
        ax.set_title(f"{lbl} {title}", fontsize=11.5, fontweight="bold", pad=6, color="#111111")
        ax.set_xlabel(subtitle, fontsize=9.2, labelpad=4, color="#222222")

    fig.suptitle(
        "Native 3D ANSYS Fluent 2021 R2 CHT Solutions (6C = 720 W, 0.030 kg/s): Translucent Al 6061-T6 Temperature & 3D Coolant Streamlines",
        fontsize=11.2,
        fontweight="bold",
        y=0.985,
        color="#111111",
    )
    plt.subplots_adjust(left=0.02, right=0.98, top=0.925, bottom=0.11, hspace=0.22, wspace=0.06)

    # Shared horizontal colorbar for Solid Temperature (305 K - 354 K)
    cbar_ax = fig.add_axes([0.18, 0.045, 0.64, 0.022])
    sm = ScalarMappable(norm=Normalize(vmin=305.0, vmax=354.0), cmap=ansys_rainbow)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    ticks = [305, 315, 325, 335, 345, 354]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t} K ({t - 273.15:.1f}°C)" for t in ticks])
    cbar.ax.tick_params(labelsize=9.0)
    cbar.set_label(
        "Solid Cold Plate Temperature (ANSYS CFD-Post Rainbow Scale, 305–354 K; Internal 3D Streamlines Colored by Coolant Velocity 0–1.2 m/s)",
        fontsize=9.2,
        fontweight="bold",
        labelpad=4,
    )

    out_fig = ROOT / "figures" / "fig9_ansys_3d_isometric.png"
    fig.savefig(str(out_fig), dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Stitched 2x2 figure -> {out_fig} ({out_fig.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
