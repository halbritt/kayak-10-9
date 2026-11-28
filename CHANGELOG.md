# Changelog

All notable changes to **Kayak 10.9** are documented in this file.

## [v0.2.4] - 2026-11-28

- **Promoted hull `iter063_cand002`** to `hull/kayak-10-9.hull.json` (`b9874f50...`), regenerating `data/kayak-10-9-specs.json` (`B_oa = 56.12 cm`, Sound Rowers `10.89`, USCA `9.14%`, `250.9 L` storage, `+1.0 m` catch width `39.7 cm` / `396.65 mm`, `-2.5 mm` narrower at the `1.0 m` station than `v0.2.3`), `docs/surface-fairing/` (`Buttocks 0.075` turn `3.38°`), `data/offsets.csv`, profile SVGs, Plates 1–8, 4K renders, molds, and H2S prints.
- **Calm-water speed deltas over `v0.2.3` (computed, not measured):** `+0.022 / +0.012 / +0.006 / +0.005 kn` at `40 / 60 / 90 / 120 W` at `225 lb` (`4.50 / 5.14 / 5.80 / 6.34 kn` calibrated; `4.50 / 5.08 / 5.66 / 6.16 kn` Michell). These gains are **computed, not measured**; the evidence is the 3-grid Dawson Rankine panel solver plus the positional ITTC-57 friction formula, and OpenFOAM CFD is a gross-penalty screen.
- **Frozen `v0.2.3` stability & catch floors (`data/rsi-v023-floors.json`, `GATES_VERSION = "12"`):** Separated the frozen `v0.2.3` `225 lb` stability floor (`GM_T = 4.1090 cm`, `GZ` at `10/20/30°`) and catch-width cap (`v0.2.3 + 2 mm` at fixed `v0.2.3` LCG `0.03946 m`) into `data/rsi-v023-floors.json`, while active `data/kayak-10-9-specs.json` and `docs/surface-fairing/controls.json` record `v0.2.4` (`GM_T = 4.1089 cm`). Updated `rsi/genome.py::_DEFAULT_PARAMS` and campaign baseline initialization to `v0.2.4`, and aligned `tests/test_forefoot.py` `z_min_m` tolerance with `Z_MIN_ABS_TOL_M = 1e-5`.
- **Re-ran matched OpenFOAM-v2606 & Capytaine 3.0 datasets on `b9874f50...`:** Updated `data/openfoam-cfd-metrics.json` and Plate 5 (`20.523 N @ 5.50 kn`, `-3.7%` vs. Epic 18X `21.31 N`; `25.754 N @ 6.20 kn`, `-5.4%` vs. Epic 18X `27.228 N`, `raw_unvalidated`), `data/capytaine-seakeeping.json`, `data/rsi-seakeeping-reference.json`, and Plate 6 (with 290-panel irregular-frequency lid and zero repaired spikes: `GM_T = 4.09 cm`, roll period `2.07 s` at `225 lb`; `GM_T = 3.16 cm`, roll period `2.36 s` at `265 lb`), and `data/windage-and-stiffener.json` (`2.28° / 4.91°` rudder trim at `15 / 22 kn` beam wind).
- **RSI harness & physics upgrades (gates versions 5–12, carried into `v0.2.4`):**
  - *Class, loads & objective (gates v9):* Racing/training scope (`l_oa_m_max = 5.4864 m`, `usca_4in_pct_min = 8.50%`, Sound Rowers reported); `225 lb` gated for stability/speed (`265/300 lb` and new `230 lb` 100-mile race load reported); `HULL_MASS_KG = 13.6`; `RACE_PACE_POWERS_W = (60, 90)` with `120 W` and `40 W` guarded by the no-loss gate; `catch_width_mm` capped at `v0.2.3 + 2 mm`; following and stern-quarter seakeeping gated against Epic 18X at `225 lb`.
  - *Positional ITTC-57 friction (gates v7):* `rsi/evaluator.py::local_friction_ratio` charges boundary-layer skin friction by axial position relative to `data/rsi-friction-reference.json`.
  - *Paired CFD tier (`rsi/paired_cfd.py`, `cad/openfoam_morph.py`):* Moves the settled baseline OpenFOAM mesh onto candidate skins along surface normals (`cfdref_*`), continuing both for 900 steps and gating on the tail drag delta (`±0.25 N`); `--cfd-mode cold` retains the 500-step cold screen.
  - *Seakeeping lid correction (gates v5):* `cad/run_capytaine_seakeeping.py::build_bem_body` includes the irregular-frequency lid mesh; both `data/capytaine-seakeeping.json` and `data/rsi-seakeeping-reference.json` reflect the lid-corrected BEM solution.

## [v0.2.3] - 2026-11-24

- Re-ran matched **OpenFOAM-v2606** (`_481094f-20260618`, `snappyHexMesh` `354,132` cells + 6-rank `interFoam` `kOmegaSST`) and **Capytaine 3.0.0** (`1,408`-panel 3D linear BEM JONSWAP seakeeping + Munk/aerodynamic crosswind rudder trim) on the `v0.2.2` whole-hull faired surface (`fcbf0bdb...`) vs. the Epic 18X scan, updating `data/openfoam-cfd-metrics.json`, `data/capytaine-seakeeping.json`, `data/windage-and-stiffener.json`, and Plates 1–8 (`20.50 ± 0.10 N @ 5.50 kn`, `-4.1%` vs. 18X; `25.86 ± 0.04 N @ 6.20 kn`, `-4.8%` total / `-22.2%` wave drag vs. 18X; `-22%` to `-26%` fewer head-chop bow dips; `2.11° / 4.54°` rudder trim at `15 / 22 kn` beam wind). Hull and CAD geometry are unchanged from `v0.2.2`.
- Checked the complete naval-architecture, OpenFOAM-v2606 CFD, Capytaine 3.0 BEM, 8-plate, 4K studio-render, and release-packaging toolchain into `cad/` (`hydro.py`, `openfoam_dicts.py`, `run_openfoam_cfd.py`, `run_capytaine_seakeeping.py`, `build_specs_and_ga.py`, `build_plates.py`, `render_studio.py`, `package_release.py`) and `data/benchmarks/` with zero external `~/.cache` or `openfoam2512` dependencies, wired `site/build_site.py` directly to the JSON datasets, and added `tests/test_naval_arch_pipeline.py`.

## [v0.2.2] - 2026-11-22

- Wired `hull/kayak-10-9.hull.json` to `kayak-gen` `DistributionV2Spec.surface_fairing` (`b67aa6c`, RFC 0091) so the parametric hull, `kayakgen build-export` station offsets/molds, all H2S/Voron female mold cavities, scale prints, and finished boat shells share one cubic B-spline hull surface from keel to sheer and bow to stern.
- Excluded singular raked stem tips (`end_distance < 0.22 m`) from the `12 x 22` least-squares B-spline domain (`end_blend_m = 0.35`, `target_beam_m = 0.500456`). Eliminates the `+0.506°` outward waterline reversal at `0.867 m` aft of bow from `v0.2.1` AND removes the `+0.322°` `0.48 m` entry ripple and `3.45° -> 3.63°` `75 mm` aft-buttock sharpening (`3.46°` in `v0.2.2`) from `7b5f2d2`, while keeping the low aft coaming (`15.6 cm` above `225 lb` WL), `10.88` Sound Rowers 4"-draft ratio, `225/265/300 lb` drafts (`<= 0.017 mm` delta), and `GZ` righting arms (`<= 0.009 mm` delta) intact. [Inspection and design controls](docs/surface-fairing/README.md)
- Regenerated all builder DXF/offset exports, finished outer shell (`fcbf0bdb...`) and 8-part `.glb`s, sample female molds, stepped-cradle and full-width strongbacks, `1:8` and `1:12` `45°` H2S `.3mf`/`.stl` packages, hydrostatic specs, plates, 4K studio renders, and monograph assets.

## [v0.2.1] - 2026-11-22

- Added `cad/build_hull_inspection_h2s.py` (`kayak-10-9-hull-inspection-h2s.3mf` and `kayak-10-9-hull-only-h2s.3mf`): a one-shot, single-piece `1:12` (`1" = 1'`, `454.9 mm` long, `326.2 mm` Z) Bambu Lab H2S bare-hull inspection print oriented at `45°` across the `340 x 320 mm` plate diagonal with keel, forefoot, and bilges facing UP (`+Z`, support-blocked) and organic tree supports enabled along 6 sheer-back stations (`-Z`) plus two `1:12` Bessel cradles.
- Pinned keel depth and scaled `D³` bilge-batten span by submerged girth (`s_wl`) in `kayak-gen`, and replaced the uniform `0.08 m` bilge round with a longitudinal ramp (`forward: 0.07 -> aft: 0.0` over `xi = -0.38..+0.05`). Restores the full `10.88` Sound Rowers 4"-draft ratio (`5.4428 m / 50.05 cm`), `4.47 / 5.08 / 5.67 / 6.17 kn` calm-water speeds at `40 / 60 / 90 / 120 W` (`225 lb`), and `10.0 mm` `GZ(20°)` while keeping the forebody bilge and forward keel groove faired.
- Added a regression test (`test_sound_rowers_ratio_and_keel_baseline_preserved`) pinning `SR_4in == 10.88`, `L_4in >= 5.442 m`, and zero keel lift, and regenerated all CAD, mold, `1:8` `.3mf`/`.stl`, hydrostatic, plate, studio render, and monograph deliverables.

## [v0.2.0] - 2026-11-22

- Faired the submerged quarter-ellipse bilge ridge and forward centreline keel groove by setting `topsides.bilge_round_m = 0.08` (`kayak-gen` RFC 0089 stage 9 symmetric `D³` batten fairing). Sound Rowers 4"-draft ratio moves from `10.88` to `10.79 <= 10.99`, USCA 4"-beam is `9.16% >= 8.50%`, and wing-paddle catch beam stays within `1 mm` (`43.0 / 39.7 / 36.2 cm` at `+0.8 / +1.0 / +1.2 m`).
- Added smooth vertex normals to `kayak-10-9-finished.glb` and `kayak-10-9-xray-cutaway.glb`, exact `y = 0` plane-slice crossing interpolation in `SculptedKayakSurface.mold_station_rings_mm`, and dynamic alignment-bore clearance in `cad/build_mold_h2s_fullwidth.py`.
- Regenerated all builder patterns/offsets, finished outer shell, 8-part boat `.glb`s, sample female molds, both full-scale strongback mold assemblies, `1:8` H2S `.3mf`/`.stl` packages, hydrostatic specs, plates, 4K studio renders, and monograph. Because `v0.2.0` fairs the full hull bilge across all three `1:8` sections, print the full `v0.2.0` plate for a matched model (existing `v0.1.0` prints can still pair with the [`v0.1.2` bow-only `.3mf`](https://github.com/halbritt/kayak-10-9/releases/download/v0.1.2/kayak-10-9-scale-1to8-h2s-bow.3mf)).

## Glue collar accessory · 2026-11-21

- Added a standalone H2S plate with four split collars for clamping both joints of the 1:8 model with small bar clamps.

## [v0.1.2] - 2026-11-21

- Traversed forward bow mold stations along the connected outer-shell section curve instead of sorting vertices by height, eliminating the `1.56 mm` keel zigzag where the bow rocker lifts `z(y=0)` slightly above adjacent keel points.
- Preserved curve order in both strongback mold generators via `SculptedKayakSurface.mold_stbd_section_mm` and regenerated the full-scale stepped-cradle and full-width mold assemblies.

## [v0.1.1] - 2026-11-21

- Faired the diagonal pinch where the stem turns into the keel. The surface now has a continuous tangent across the original crease and retains the 135 × 56 mm elliptical forefoot profile.
- Added a bow-only H2S plate for existing 1:8 models. The bulkhead and alignment sockets fit the v0.1.0 midbody and keys.
- Regenerated both outfitted boat views, the outer shell, complete scale model, tooling assemblies, hydrostatic summary and monograph. The forward mold cavities now use transverse cuts through the shaped bow. The builder package includes a finished-surface DXF with closely spaced bow sections.

## [v0.1.0] - 2026-11-20

### Added
- **Canonical Hull & Outfitting Specification (`hull/kayak-10-9.hull.json`, `cad/`):**
  - 18-foot USCA & Sound Rowers Fast Sea Kayak (`L_oa = 5.470 m` CAD / `5.480 m` with over-stern gudgeon, `B_oa = 56.23 cm`, `B_4in = 50.05 cm`, Sound Rowers 4"-draft ratio `10.88 <= 10.99`, USCA 4"-beam `9.15% >= 8.50%`), generated via [`kayak-gen`](https://github.com/halbritt/kayak-gen) (`cabbd21`).
  - Epic 18X / Stellar S18R-style 3D rounded bow (`r_LE = 3.8 mm` leading-edge bullnose, `26 x 23 mm` nose crown fillet, `135 x 56 mm` forefoot curve) and `11 mm` stern tip fillet.
  - 2-bulkhead (`-0.95 m` forward BH + `+0.44 m` slanted seat BH) + contoured `5.5 L` starboard DIY carbon day pod (`+0.66 m, y = +11.8 cm`) + co-cured `+64 g` cruciform (`+`) rear-deck UD-carbon stiffener grid (`1.79 mm` calculated deflection @ `180 lbf`) + flush `60 mm` internal UD-carbon keel strap (`253.3 L` total sealed dry storage).
- **Comparative Hydrodynamics & Seakeeping Datasets (`data/`):**
  - Matched OpenFOAM-v2512 `snappyHexMesh` + `interFoam` free-surface RANS (`5.50` & `6.20 kn`, `raw_unvalidated` comparative), Capytaine 3.0 3D linear BEM JONSWAP seakeeping (`1,408` panels), and 4-load (`213 / 225 / 265 / 300 lb`) hydrostatic righting-arm (`GZ`) datasets.
- **3D-Printed Female Mold, Stepped Clamping Strongback & 1:8 Scale H2S `.3MF` Tooling:**
  - Full-length 17-station (`324.0 mm` H2S Z-height) split-half female hull mold seated in a stepped, `8°` gib-wedge-clamping `18 mm` Baltic-birch torsion-box strongback (`cad/build_stepped_cradle_strongback.py`), plus Voron `600³` and Bambu Lab H2S dovetail/full-width sample mold `.stl` generators.
  - Single-plate Bambu Lab H2S (`340 x 320 x 340 mm`) `1:8` scale (`683.75 x 70.29 x 42.07 mm`) support-free vertical bulkhead-split `.3mf` & watertight `.stl` print package (`cad/build_model_1to8_h2s.py`).
- **Self-Contained Public Monograph & Interactive 3D Viewer (`site/`, `.github/workflows/pages.yml`):**
  - GitHub Pages site (`https://halbritt.github.io/kayak-10-9/`) with multi-model in-browser `Online3DViewer`, 4K orthographic studio renders, 8 naval-architecture plates, tooling cross-sections, and permanent `/releases/latest/download/...` asset links.
