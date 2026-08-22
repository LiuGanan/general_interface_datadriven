# Deformation cases for manuscript Figs. 3--5

This directory is the self-contained public package for the zero-thickness generalized-interface deformation examples. `inputs/Job-2.inp` is the DDCM mesh used for the six interface calculations; `inputs/Job-3.inp` and `inputs/a.f` generate the finite-thickness Abaqus reference. The Fig. 3 geometry/model definition and the Fig. 4 forward-gradient and Fig. 5 reverse-gradient results are therefore traceable to one package.

Material databases are **not stored in this repository**. `KDdd/projectors.py` generates the bulk, membrane, and cohesive records in memory from each JSON configuration. `generate_datasets.py` is the explicit generation/audit entry point. The CSV files under `data/` are raw or display-coordinate case results used by the manuscript figures, not material databases.

## Requirements

- Python 3.10 or newer.
- Exact verified Python packages in `requirements.txt`: NumPy 2.3.3, SciPy 1.16.2, pandas 2.3.3, and Matplotlib 3.10.7.
- Abaqus 2023 plus Intel Fortran Classic only if the finite-thickness reference is regenerated. The packaged reference CSVs allow all Python-side checks and plots without Abaqus.

From this directory:

```powershell
python -m pip install -r requirements.txt
python run_case.py --list
python tests/verify_package.py
```

## Paper cases and resolved configurations

The six JSON files are portable: `source_root` resolves to this directory, the mesh is `inputs/Job-2.inp`, no external dataset path is used, and compact raw outputs are written by `run_case.py`.

| Figure | gradient | alpha | configuration | result tag | nonzero steps | Em | Kt / Kn | bending Bt / Bn | database records (bulk / membrane / cohesive) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| Fig. 4 | forward | 0.2 | `configs/forward_alpha02.json` | `j2605_a02_shrink2_m005_k060_140_b3` | 10 | 5 | 60 / 140 | 3 / 3 | 814097 / 962 / 6820 |
| Fig. 4 | forward | 0.5 | `configs/forward_alpha05.json` | `j2604_a05_soft_b30` | 10 | 280 | 520 / 825 | 30 / 30 | 814097 / 962 / 6820 |
| Fig. 4 | forward | 0.8 | `configs/forward_alpha08.json` | `j2604_a08_soft_b25` | 10 | 280 | 520 / 825 | 25 / 25 | 814097 / 962 / 52490 |
| Fig. 5 | reverse | 0.2 | `configs/reverse_alpha02.json` | `reverse_fixed_a02` | 12 | 280 | 82 / 213 | 25 / 25 | 814097 / 962 / 52490 |
| Fig. 5 | reverse | 0.5 | `configs/reverse_alpha05.json` | `revopen_a05_k82_n96_r3` | 4 | 90 | 82 / 96 | 25 / 25 | 814097 / 962 / 215586 |
| Fig. 5 | reverse | 0.8 | `configs/reverse_alpha08.json` | `revopen_a08_k79_n51_r6` | 4 | 26 | 79 / 51 | 25 / 25 | 814097 / 962 / 215586 |

All quantities use the units of the input deck and manuscript. The full parameter set, including grid bounds, metric moduli, tolerances, load factors, and KD-tree options, is retained in each JSON rather than duplicated here.

## Run and generate the material databases

Resolve and parse all six cases without allocating the full databases or solving:

```powershell
python run_case.py --config configs/forward_alpha02.json --dry-run
python run_case.py --config configs/forward_alpha05.json --dry-run
python run_case.py --config configs/forward_alpha08.json --dry-run
python run_case.py --config configs/reverse_alpha02.json --dry-run
python run_case.py --config configs/reverse_alpha05.json --dry-run
python run_case.py --config configs/reverse_alpha08.json --dry-run
python generate_datasets.py --all --audit-only
```

Actually generate one case's databases in memory and verify their record counts:

```powershell
python generate_datasets.py --config configs/reverse_alpha05.json
```

The small wiring test uses a deliberately coarse database and relaxed smoke-only convergence thresholds; it is not a manuscript accuracy calculation:

```powershell
python run_case.py --config configs/smoke.json --no-write-results
```

Run a paper case:

```powershell
python run_case.py --config configs/forward_alpha05.json
```

The compact outputs are written to `outputs/runs/<tag>/`:

- `final_interface_raw.csv`: final left/right interface nodes with initial coordinates, raw deformed coordinates, and displacements;
- `convergence_raw.csv`: load factor, iteration count, convergence flag, final local error, total distance, and changed-index count for every nonzero load step;
- `run_summary.json`: raw-coordinate provenance and convergence summary.

These two CSV tables are the direct inputs accepted by the Fig. 4 and Fig. 5 plot programs. They are intentionally smaller than the historical solver export tree.

## Recreate Figs. 4 and 5

Recreate the archived paper tracks:

```powershell
python plots/plot_fig4.py
python plots/plot_fig5_raw.py --check-golden
python plots/plot_fig5_display.py
```

After running all three forward or reverse configurations, replace the archived DDCM input by the newly generated raw output:

```powershell
python plots/plot_fig4.py --run-results-root outputs/runs
python plots/plot_fig5_raw.py --input-track runs
python plots/plot_fig5_display.py
```

`plot_fig5_display.py` consumes the raw output of `plot_fig5_raw.py`; it never overwrites that raw table.

### Raw versus display coordinates

Numerical regression, error metrics, intersection checks, and convergence statements must use only raw coordinates.

- Fig. 4 keeps `x_display = x_raw` and applies one common affine map to both DDCM sides for each alpha: `y_display = s y_raw + b`. The exact `s` and `b` values and round-trip residuals are in `data/fig4/fig4_yspan_transform_manifest.csv`. The transform matches the plotted vertical span only; it is not a computed displacement correction.
- Fig. 5 keeps `x_display = x_raw` and applies one common endpoint-affine map to both DDCM sides for each alpha. Exact parameters are in `data/fig5/display/golden/reverse_gradient_endpoint_aligned_tnr_24pt_compact_transform_manifest.csv`. The largest archived display-only vertical shift is about 0.408658 at alpha=0.8.
- Both figure source tables retain `Raw_Deformed_X/Y` and `Display_Deformed_X/Y` as separate columns. Display coordinates must not be used in numerical assertions.

## Known convergence limitation

For the archived reverse-gradient alpha=0.2 case (`reverse_fixed_a02`), only 6 of 12 nonzero load steps satisfy the configured convergence criteria: `all_steps_converged=False`. The final load step does converge: `final_step_converged=True`. This limitation applies to Fig. 5 and must be disclosed; endpoint display alignment does not alter it. The other two archived reverse cases converge at all 4 nonzero steps.

## Mesh node counts

`Job-2.inp` contains 9,193 unique Abaqus node cards. Of these, 801 are not referenced by any element and 111 occur only in the two pressure-node positions of the six-node `COH2D4P` cards. The Python displacement formulation uses the four displacement nodes of each cohesive element, so the actual displacement mesh has `9193 - 801 - 111 = 8281` nodes. It contains 8,010 `CPE4` bulk elements and 110 `COH2D4P` interface elements. This is a representation difference, not missing displacement data.

## Regenerate the finite-thickness Abaqus reference

Prepare both material-gradient input decks without invoking Abaqus:

```powershell
python reference/generate_references.py --prepare-only
```

On a licensed Abaqus installation with the Fortran user-material toolchain available:

```powershell
python reference/generate_references.py --gradients forward reverse
```

The generator changes only the three gradient section assignments in a local copy of `Job-3.inp`, runs Abaqus with `a.f`, and calls `reference/extract_abaqus_history.py` at load factors 0.25, 0.50, 0.75, and 1.00. ODB files are deliberately not shipped because they are large and reproducible. The packaged reverse reference history and reaction CSVs are retained as manuscript case results.

## Expected runtime and provenance

On the audit workstation, six dry-runs together took about 7 s; the coarse one-step smoke solve took about 1--3 s. Archived full reverse cases took roughly 63 s for alpha=0.5 and 0.8 and 228 s for the alpha=0.2 numerical-equivalent run. Runtime depends strongly on CPU, SciPy build, and KD-tree worker settings. Abaqus reference generation previously required about one minute but is installation-dependent.

`provenance.json` records the unique source tree, SHA-256 hashes, and every portable edit. `tests/validation_report.json` records the package checks performed before publication.
