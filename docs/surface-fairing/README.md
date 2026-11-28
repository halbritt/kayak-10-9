# Whole-hull fairing of Kayak 10.9

Both the `v0.2.2`/`v0.2.3` hull and the promoted `v0.2.4` hull (`iter063_cand002`) use a single cubic B-spline fit from keel to sheer and bow to stern via `kayak-gen` `DistributionV2Spec.surface_fairing` (RFC 0091). The earlier `v0.2.1` forebody had a small knuckle 0.867 m aft of the bow where a girth-dependent section fairing reached its maximum span. At 70 mm above the keel, the line briefly turned outward by 0.506° across adjoining 50 mm spans. Both `v0.2.3` and `v0.2.4` keep turning inward through the 0.40–0.70 m stem blend and the 0.70–1.02 m span-cap interval across all checked waterlines.

![Forward waterline tangent change](entry-waterline.png)

## Geometry and controls

`hull/kayak-10-9.hull.json` (`v0.2.4`) sets `distribution_v2.surface_fairing.target_beam_m = 0.4998827714209161` (`0.500456` in `v0.2.3`). The design net has 441 longitudinal stations and 129 equal-girth samples per half section. The least-squares cubic surface uses 12 longitudinal and 22 transverse spans, excluding singular stem tips within 220 mm of the ends (`0.88 * end_preserve_m`, with `end_preserve_m = 0.25` m, `end_blend_m = 0.35` m, and `boundary_preserve_frac = 0.12`). Output tessellation, `kayakgen build-export` station offsets and molds, the outfitted assembly, finished station DXF, and all H2S/Voron female mold builders sample the same net. Use the finished outer shell (`b9874f50...`; `fcbf0bdb...` in `v0.2.3`) for sculpted-end hull measurements.

## What changed in v0.2.4

- Across 0.70–1.02 m aft of the bow on waterlines `0.06..0.1016 m`, signed waterline turn stays between `-0.024°` and `-0.088°` (`-0.033°` to `-0.091°` in `v0.2.3`). At the `75 mm` buttock near the stern, peak change of turn over adjoining `50 mm` spans drops from `3.46°` (`v0.2.3`) to `3.38°` (`v0.2.4`).
- At the four forebody check stations (`-2.10`, `-1.65`, `-1.35` and `-0.95 m`), peak transverse curvature change on the finished mesh improves from `118–190 m⁻²` (`v0.2.3`) to `90–169 m⁻²` (`v0.2.4`), with `0.0 mm` keel groove (`0.22 mm` in `v0.1.2`).
- In `deviation.json` / `displacement.png` comparing `v0.2.3` (`fcbf0bdb...`) and `v0.2.4` (`b9874f50...`), `p95` surface displacement is `2.92` / `2.87 mm`, with maximum `5.88` / `5.89 mm` on the raised stern rocker at `x = +2.51 m`.
- At 4 inches the finished length and beam in `v0.2.4` are `5442.558` and `499.902 mm` (`SR_4in = 10.89`, `USCA_4in = 9.14%`), with `123.771 kg` seawater displacement (`126.021 kg` in `v0.2.3`). At equal loads of `225`, `265`, and `300 lb` (`KG = 0.25 m`), `v0.2.4` drafts deepen by `1.16` to `1.22 mm` (`89.80`, `99.70`, `108.11 mm`), `225 lb` initial `GM` is `4.11 cm` (`4.1089 cm`), and `GZ(10/20/30°)` at `225 lb` rises to `6.56 / 10.00 / 7.98 mm` (from `6.54 / 9.96 / 7.90 mm` in `v0.2.3`).
- `controls.json` records `v0.2.3` (`reference`) against `v0.2.4` (`candidate`). Its `1 mm / 2 mm` `passed` check was defined for an in-place spline refit (`v0.2.1 -> v0.2.2`), so intentional `v0.2.4` shaping (`-5.95 mm` narrower at the seat in own-frame slice and `+1.22 mm` deeper draft) marks `controls.json` `passed: false`; for ongoing optimization, `data/rsi-v023-floors.json` freezes the `v0.2.3` `225 lb` stability floor and fixed-station catch-width cap (`v0.2.3 + 2.0 mm`, `+1.79 mm` at `+1.2 m` for `v0.2.4`).

[Full hull lines and reflections](hull-lines.png) · [Surface displacement map](displacement.png) · [Cut-by-cut readings and STL hashes](fairness.json) · [Mesh-distance readings](deviation.json) · [Load cases and comparison tolerances](controls.json)

## Reproduction

Extract each tagged release's outer-shell STL from its 3D assemblies archive and keep the files under separate paths. From the repository root run:

```sh
python3 cad/build_finished.py
python3 cad/inspect_fairness.py v0.1.2=old-012.stl v0.2.1=old-021.stl v0.2.3=old-023.stl v0.2.4=build/finished/kayak-10-9-outer-shell.stl --out build/fairness
python3 cad/check_fairing_controls.py old-023.stl build/finished/kayak-10-9-outer-shell.stl
python3 -m unittest discover -s tests -v
```

The load check balances displaced volume and longitudinal moment on the inclined mesh with free trim at heel, seawater density `1025 kg/m³`, and zero transverse CG. It clips the upper catch contour at `100 mm` above the loaded waterline and measures widths at the upright LCG and `0.8–1.2 m` forward in `0.1 m` steps. The evidence concerns the digital hull.

This run used Python 3.12.3, kayak-gen revision `7273205`, NumPy 2.5.5, SciPy 1.18.1, trimesh 5.2.2, VTK 9.7.2, PyVista 0.49.3, Matplotlib 3.11.2, ezdxf 1.4.5, NetworkX 3.7, and Shapely 2.2.0.
