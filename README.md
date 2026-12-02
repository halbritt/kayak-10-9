# Kayak 10.9 — 18-Foot Fast Sea Kayak Design, Composite Tooling & 3D-Print Package

**Live Monograph & Interactive 3D Viewer:** **[https://halbritt.github.io/kayak-10-9/](https://halbritt.github.io/kayak-10-9/)**

**Kayak 10.9** is an open-hardware 18-foot Fast Sea Kayak (`L_oa = 5.470 m` CAD / `5.480 m` with over-stern gudgeon, `B_oa = 55.66 cm`, `B_4in = 50.04 cm`, Sound Rowers 4"-draft ratio **`10.88 <= 10.99`**, USCA 4"-beam **`9.15% >= 8.50%`**) generated and evaluated with [`halbritt/kayak-gen`](https://github.com/halbritt/kayak-gen). It combines a wing-cut forward catch (`39.5 cm` at `+1.0 m`) and low `14.8 cm` rear deck with `249.2 L` of sealed dry storage (`96.7 L` bow + `5.5 L` contoured starboard carbon day pod + `147.0 L` unified stern) for day racing and minimalist watermaker expeditions.

## Latest Release Downloads (Auto-Advancing `/releases/latest/`)

Heavy 3D meshes, slicer plates, and full-scale CAD exports are published on **[GitHub Releases](https://github.com/halbritt/kayak-10-9/releases/latest)** to keep repository clones lightweight:

| Deliverable | Direct `"Latest"` Download | Contents |
| --- | --- | --- |
| **Glue collars for small bar clamps** | [Download the H2S clamp-ring 3MF](https://github.com/halbritt/kayak-10-9/releases/download/glue-collars-v1/kayak-10-9-scale-1to8-h2s-glue-collars.3mf) | Four split collars for the two model joints. [Placement and use](docs/glue-collars.md) |
| **One-Shot Bare-Hull Inspection `.3MF` (`1:12` H2S `45°`)** | [`kayak-10-9-hull-inspection-h2s.3mf`](https://github.com/halbritt/kayak-10-9/releases/latest/download/kayak-10-9-hull-inspection-h2s.3mf) | Single-piece `454.9 mm` (`1:12`, `1" = 1'`) bare hull oriented at `45°` across the H2S diagonal (`326.2 mm` Z, keel/forefoot/bilges UP, tree supports enabled on sheer back ONLY) + `2x` `1:12` cradles |
| **Bow section · 1:8 H2S** | [Download the bow-only 3MF](https://github.com/halbritt/kayak-10-9/releases/latest/download/kayak-10-9-scale-1to8-h2s-bow.3mf) | Fore section matching the `v0.2.6` whole-hull faired midbody, bulkhead face down (for `v0.1.0` prints, use [`v0.1.2`](https://github.com/halbritt/kayak-10-9/releases/download/v0.1.2/kayak-10-9-scale-1to8-h2s-bow.3mf)). |
| **1:8 Scale Bambu Lab H2S `.3MF`** | [`kayak-10-9-scale-1to8-h2s-plate.3mf`](https://github.com/halbritt/kayak-10-9/releases/latest/download/kayak-10-9-scale-1to8-h2s-plate.3mf) | Single-plate (`340 x 320 x 340 mm`) support-free vertical bulkhead-split `1:8` scale model (`683.8 x 69.6 x 42.1 mm`), `6x` octagonal shear keys, and `2x` Bessel-station desk stands |
| **1:8 Scale Watertight `.STL` Set** | [`kayak-10-9-scale-1to8-stls.zip`](https://github.com/halbritt/kayak-10-9/releases/latest/download/kayak-10-9-scale-1to8-stls.zip) | Individual watertight `.stl` sections (`01_bow`, `02_cockpit`, `03_stern`, keys, stands) + uncut `683.75 mm` solid `.stl` |
| **Full-Scale Builder DXFs & Offsets** | [`kayak-10-9-builder-dxf-offsets.zip`](https://github.com/halbritt/kayak-10-9/releases/latest/download/kayak-10-9-builder-dxf-offsets.zip) | `finished-stations.dxf` (faired surface in millimetres, with 10 mm bow spacing and a centerline profile), base-hull `station_molds.dxf` (`29` stations), `sections.dxf`, `offsets.csv`, profile SVGs, and `kayak-10-9.hull.json` |
| **Full-Scale 3D-Printed Mold `.STL` Samples** | [`kayak-10-9-female-mold-stls.zip`](https://github.com/halbritt/kayak-10-9/releases/latest/download/kayak-10-9-female-mold-stls.zip) | Watertight zero-undercut female hull & deck mold stations for Bambu Lab H2S (unsplit forward + midship slicer-dovetail) and Voron Phoenix `600³` (`45°` diagonal Station 06) |
| **Interactive 3D `.GLB` & Outer OML `.STL`** | [`kayak-10-9-3d-assemblies.zip`](https://github.com/halbritt/kayak-10-9/releases/latest/download/kayak-10-9-3d-assemblies.zip) | 8-part finished `.glb`, smoked-deck X-ray `.glb`, H2S stepped wedge-clamping Baltic-birch strongback `.glb`, and `kayak-10-9-outer-shell.stl` |
| **Checksums** | [`SHA256SUMS.txt`](https://github.com/halbritt/kayak-10-9/releases/latest/download/SHA256SUMS.txt) | SHA-256 digests for all release archives and `.3mf` assets |

## Repository Layout

- [`hull/kayak-10-9.hull.json`](hull/kayak-10-9.hull.json) — Canonical `kayak-gen` `DistributionV2` parametric hull & deck definition (`surface_fairing` enabled).
- [`cad/`](cad/) — Self-contained Python generators and physics runners (`deck_geometry.py`, `outfitting_geometry.py`, `hydro.py`, `build_finished.py`, `build_specs_and_ga.py`, `build_plates.py`, `render_studio.py`, `run_openfoam_cfd.py`, `run_capytaine_seakeeping.py`, `package_release.py`, strongback/mold builders, and `1:8` / `1:12` H2S print generators).
- [`data/`](data/) — Hydrostatic, OpenFOAM-v2606 RANS (`raw_unvalidated`), Capytaine 3.0 3D BEM seakeeping, windage/stiffener JSON datasets, RSI floor/friction/seakeeping references, benchmark reference meshes (`data/benchmarks/`), station `offsets.csv`, and profile SVGs.
- [`site/`](site/) — Static site builder (`build_site.py`, `styles.css`) deployed to [GitHub Pages](https://halbritt.github.io/kayak-10-9/) via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

## Rebuilding Locally

With a Python 3.12 environment containing [`kayak-gen`](https://github.com/halbritt/kayak-gen), `numpy`, `scipy`, `trimesh`, `vtk`, `pyvista`, `matplotlib`, `ezdxf`, `networkx`, `shapely>=2.1`, `capytaine>=3.0`, and OpenFOAM-v2606:

```bash
python3 cad/build_finished.py                    # -> build/finished/ (outer STL, both 8-part GLBs, finished stations DXF)
python3 cad/build_specs_and_ga.py                # -> data/kayak-10-9-specs.json + Plates 2 & 7
python3 cad/build_plates.py                      # -> Plates 1, 3, 4 & 8
python3 cad/render_studio.py                     # -> 4K PBR studio renders
python3 cad/run_openfoam_cfd.py                  # -> data/openfoam-cfd-metrics.json + Plate 5 (OpenFOAM-v2606)
python3 cad/run_openfoam_cfd.py --replot         # -> Plate 5 redrawn from the finished cases (no solving)
python3 cad/run_capytaine_seakeeping.py          # -> data/capytaine-seakeeping.json + data/windage-and-stiffener.json + Plate 6
python3 cad/build_stepped_cradle_strongback.py   # -> build/mold_stepped_cradle_assy/
python3 cad/build_model_1to8_h2s.py              # -> build/model_1to8_h2s/ (.3mf + .stl)
python3 cad/build_hull_inspection_h2s.py         # -> build/hull_inspection_h2s/ (1:12 45-deg .3mf)
python3 site/build_site.py --dist _site          # -> _site/index.html
```

Current source builds and the `v0.2.6` release downloads use the promoted whole-hull faired surface (`32f187f6...`; [whole-hull fairness and `v0.2.5 -> v0.2.6` comparison](docs/surface-fairing/README.md)), with all 8 plates, hydrostatic specs, OpenFOAM-v2606 RANS drag, and Capytaine 3.0 3D BEM seakeeping datasets (with lid irregular-frequency removal) computed directly on the finished surface. Calm-water speed gains over `v0.2.5` (`+0.004 / +0.002 / +0.004 / +0.007 kn` at `40 / 60 / 90 / 120 W` at `225 lb`) are **computed, not measured**; the evidence is the 60-station Dawson Rankine panel solver read from its wave field with each hull at its own sinkage and trim (the running pose), plus the ITTC-57 friction formula with no credit for a decrease, and OpenFOAM CFD is a gross-penalty screen. The gain is in the running pose: at level pose the same solver reads `v0.2.6` level with `v0.2.5` or slightly worse (`+0.006 N` at `5.5 kn`). `v0.2.5` gained `+0.016 / +0.009 / +0.003 / +0.002 kn` over `v0.2.4`, and `v0.2.4` `+0.022 / +0.012 / +0.006 / +0.005 kn` over `v0.2.3`, on the earlier basis of a 3-grid level-pose panel solver plus the positional ITTC-57 friction formula.

## Epistemological Scope & Licenses

Per `kayak-gen` release discipline, all analytical (`ITTC-57`, Michell, Dawson Rankine panel solver), OpenFOAM-v2606 `interFoam` RANS (`raw_unvalidated`), Capytaine 3.0 3D linear BEM seakeeping, hydrostatic `GZ`, and laminate deflection results are **calculated comparative predictions**, not tow-tank-calibrated guarantees. Code in `cad/` and `site/` is [MIT licensed](LICENSE); hull geometry, CAD/mold/print exports, and documentation are licensed under [CC BY 4.0](LICENSE-HARDWARE.md).
