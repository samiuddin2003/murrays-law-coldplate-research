# Coupled Conjugate Heat Transfer and Thermo-Mechanical Stress Analysis of Bio-Inspired Murray's Law EV Battery Cold Plates

[![Elsevier Manuscript](https://img.shields.io/badge/Manuscript-Elsevier%20LaTeX%20PDF-blue)](paper/paper.pdf)
[![CAD Models](https://img.shields.io/badge/CAD-.STEP%20%26%20.STL%20(CadQuery)-green)](cad/)
[![Python](https://img.shields.io/badge/Python-3.12%20(FVM%20%2B%20Gmsh%20%2B%20scikit--fem)-orange)](src/)

A 100% open-source, reproducible computational mechanics research package investigating **coupled Conjugate Heat Transfer (CFD) and Thermoelastic Stress (FEA)** across four area-matched ($\phi_f = 0.340$) $200 \times 120 \times 6\text{ mm}$ Aluminum 6061-T6 electric vehicle (EV) battery cold plates under 2C–6C fast charging and localized cell-tab hotspots.

---

## Key Research Findings

| Topology ($\phi_f = 0.340$) | $\Delta P$ [Pa] (0.030 kg/s) | $T_{\max}$ [$^\circ$C] (6C) | $\Delta T_{\max}$ [$^\circ$C] (6C) | Active $\sigma_{vM,\max}$ [MPa] (6C) | Global $\sigma_{vM,\max}$ [MPa] (6C) | $\mathrm{SF}_{\text{act}}$ | PEC (6C) | **THMI (6C)** | **THMI (4C Hotspot)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Design A:** Parallel | 1,330.1 | 66.14 | 21.25 | 151.87 | 218.11 | 1.82 | 1.000 | 1.000 | 1.000 |
| **Design B:** Serpentine | 18,549.9 | **60.61** | **19.98** | 105.87 | **164.81** | 2.61 | 0.668 | 0.478 | 0.539 |
| **Design C:** Murray's Law | **990.7** | 84.52 | 34.21 | 105.89 | 277.15 *(> yield)* | 2.61 | 0.991 | **1.062** | **1.147** |
| **Design D:** Murray-SR *(Proposed)* | 1,028.1 | 84.64 | 33.36 | **105.76** | 274.40 *(< yield)* | **2.61** | 0.965 | 1.058 | 1.143 |

1. **Hydraulic Advantage:** Murray's law topologies reduce pressure drop by **22.7%–25.5%** vs. Parallel and **94.5%–94.7%** vs. Serpentine.
2. **30.4% Active Thermal Stress Reduction:** Parallel headers suffer the highest active von Mises stress (**151.9 MPa**, $\mathrm{SF} = 1.82$ at 6C) due to rigid $90^\circ$ header-to-channel thermal constraint near bolted corners; Murray architectures cut active stress to **105.8 MPa** ($\mathrm{SF} = 2.61$).
3. **Stress-Relieved Fillets Prevent Yielding:** Adding $R = 2.4\text{ mm}$ curvature-continuous bifurcation fillets and outer-branch width bias (Design D) reduces 6C global peak stress from **277.2 MPa** (above Al 6061-T6 yield of 276 MPa) down to **274.4 MPa**, while cutting $\Delta T_{\max}$ by 2.5%.
4. **Multi-Physics Ranking Inversion:** Evaluating designs with the proposed **Thermo-Hydraulic-Mechanical Index (THMI)** reverses conventional PEC rankings, elevating Murray architectures above Parallel across all fast-charging and localized hotspot conditions.

---

## Visual Overview

### Cold Plate Topologies (Exact $\phi_f = 0.340$ Area Matching)
![Cold Plate Geometries](figures/fig1_geometries.png)

### Coupled Thermal-Stress Contours at 6C Ultra-Fast Charging (720 W)
![von Mises Thermal Stress](figures/fig5_thermal_stress.png)

---

## Verification & Validation Summary
* **CFD Analytical Benchmark (Shah & London 1978):** Matches laminar rectangular duct $f\cdot Re$ within **2.58%–4.18%** across $\alpha^* \in [0.25, 0.50]$, with discrete mass conservation error $< 4 \times 10^{-12}$.
* **FEA Analytical Benchmark:** Matches exact biaxial constrained heated plate stress ($72.8078\text{ MPa}$) to **0.0000%** error using quadratic $P_2$ triangular elements.
* **3-Level Grid Independence Study (Roache GCI):** Fine-grid ($240 \times 144$ CFD, $34\text{k–}41\text{k}$ FEA triangles) $\mathrm{GCI}_{\text{fine}} = 1.46\%$ on $T_{\max}$, $0.85\%$ on $\Delta T_{\max}$, and global energy balance error $2.12 \times 10^{-6}$.

---

## Repository Structure

```text
murrays-law-coldplate-research/
├── cad/                  # Parametric 3D .STEP & .STL CAD models (CadQuery)
│   ├── export_cad.py
│   ├── parallel_{machined_base.step, machined_base.stl, full_assembly.step}
│   ├── serpentine_{machined_base.step, machined_base.stl, full_assembly.step}
│   ├── murray_{machined_base.step, machined_base.stl, full_assembly.step}
│   └── murray_sr_{machined_base.step, machined_base.stl, full_assembly.step}
├── src/                  # Verified open-source CFD, FEA, V&V, and plotting suite
│   ├── geometry.py       # Exact Shapely parametric cold plate definitions
│   ├── cfd_solver.py     # Staggered-MAC Navier-Stokes + 2-layer CHT solver
│   ├── fea_solver.py     # Gmsh + scikit-fem P2 thermoelasticity & fatigue solver
│   ├── validation.py     # Shah-London, analytical FEA, and 3-level GCI suite
│   ├── run_experiments.py# Parallel 40-case coupled parametric study runner
│   └── plot_figures.py   # Publication-grade 300 DPI figure generator
├── results/              # Quantitative validation JSON & 40-case CSV dataset
│   ├── validation.json
│   └── parametric_results.csv
├── figures/              # All 7 publication-grade 300 DPI figures
└── paper/                # Elsevier two-column LaTeX manuscript & compiled PDF
    ├── paper.tex
    ├── references.bib
    └── paper.pdf
```

---

## Reproducing All Results

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Export all 12 parametric 3D CAD models (.STEP & .STL)
python cad/export_cad.py

# 2. Run analytical CFD/FEA verification & 3-level GCI mesh study
python src/validation.py

# 3. Execute all 40 coupled CFD + FEA simulations (parallelized across 4 cores)
python src/run_experiments.py

# 4. Generate all 7 publication-grade 300 DPI figures
python src/plot_figures.py

# 5. Compile Elsevier LaTeX manuscript
cd paper && pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```
