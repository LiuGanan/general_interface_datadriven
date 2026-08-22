# Strict model-free double-Gaussian peel case

This directory is the reviewer-facing reproduction package for the paper's
rough-interface peel example.  It contains one scientific case only:

- a uniformly bonded, zero-thickness interface with two Gaussian peaks;
- the strict file-backed KD/KD solver;
- the validated loading window `0 < U_y <= 7 mm`;
- no membrane contribution, manual front release, analytic projection,
  patterned bonding, flat peel, or 1-nearest-neighbour ablation.

The complete scientific configuration is `configs/full_u7.json`.  The small
`configs/smoke.json` profile is a wiring check and must not be interpreted as a
reduced validation result.

## Validated scope

The full KDDD calculation uses 70 uniform increments up to `U_y = 7 mm`.  The
frozen comparison in `reference/u7` gives:

- force NRMSE: `4.029666%`;
- force-displacement work error: `+4.089248%`;
- final damage RMSE: `0.0179023`;
- damage-front history RMSE: `0.175048 mm`;
- final Abaqus/KDDD `d >= 0.5` fronts: `12.5625/12.9375 mm`;
- peel-arm centreline RMSE for initial `x <= 35 mm`: `0.0033524 mm`;
- 70/70 fixed-damage rebalances accepted, with maximum residual
  `0.00650715 N`.

The same algorithm was not validated as a successful terminal `U_y = 8 mm`
result.  Near `U_y = 7.8 mm`, the KDDD crack front selects a nonphysical jump
to a different branch.  The U7 result must not be presented as evidence that
this U8 limitation has been resolved.

## Python environment

The package was checked with Python 3.13.7 and the pinned packages in
`requirements.txt`:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Linux/macOS users can replace the executable with `.venv/bin/python`.

## Fast reviewer check

Generate the deliberately small mesh and material databases, then run tests
and the one-step solver check:

```powershell
python mesh/generate_rough_peel_mesh.py --profile smoke --force
python generate_datasets.py --profile smoke --force
python -m unittest discover -s tests -v
python run_case.py --profile full --dry-run
python run_case.py --profile smoke --check-data --verify-hashes --quiet
python postprocess/plot_u7.py --verify-only
```

The measured smoke solver time on the preparation machine is recorded in the
verification section below.  It checks imports, mesh parsing, three file-backed
databases, both KD projections, finite-element assembly and the solver loop.  It
does not verify the U7 force or damage curves.

No generated smoke or full material database (`.npz`, `.npy` or text table) is
included in the public package.  Both profiles are created locally by
`generate_datasets.py`; their expected dimensions and SHA256 values remain in
`data/manifest.json` for audit.

## Full U7 reproduction

The complete material databases are intentionally not stored as ordinary Git
objects.  Generate them deterministically:

```powershell
python mesh/generate_rough_peel_mesh.py --profile full
python generate_datasets.py --profile full
python run_case.py --profile full --check-data --verify-hashes --quiet
```

`generate_datasets.py` uses seed `20260727`.  The full data comprise two bulk
databases with 484,471 states each and a cohesive database with 9,911,036 rows
over 61 incoming-damage slices.  The cohesive NPZ is 277,509,270 bytes
(264.65 MiB), exceeding GitHub's 100 MiB ordinary-Git file limit.  The expected
file sizes and SHA256 values are in `data/manifest.json`.  A tagged release
asset is intentionally not provided: the public deliverable contains the
generator only, and the manifest URL remains `null`.  See the official
[GitHub large-file documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

The original full solve took approximately 4,036 seconds (67.3 minutes) on the
preparation machine.  This is a measured reference, not a hardware-independent
runtime guarantee.  Dataset generation and KD-tree construction can require
substantially more memory than the 315 MiB stored data size.

Solver outputs are written below `result_compare/` in the package.  The
configuration and all data paths stored in this public package are relative;
the resolved runtime record naturally contains the absolute path of the user's
clone.

## Frozen reference and post-processing

`reference/u7` contains the compact source tables used for the paper figure,
including force, damage-front, final-damage, centreline and rebalance data for
both methods.  `expected/metrics_u7.json` contains the corresponding numerical
acceptance values.

Verify the tables without plotting:

```powershell
python postprocess/plot_u7.py --verify-only
```

Create the compact five-panel audit plot:

```powershell
python postprocess/plot_u7.py
```

## Abaqus reference calculation (optional)

The core KDDD reproduction does not require an Abaqus license.  The package
includes the exact Abaqus input deck that generated the reference trajectory,
the output-only UVARM subroutine, and the ODB extractor.  The deck reaches
`U_y = 8 mm`; the adopted U7 snapshot is selected from that trajectory.

With Abaqus 2023 and a compatible Fortran compiler:

```powershell
Set-Location abaqus
abaqus job=rough_peel_nh_u8_medd_uvarm `
  input=rough_peel_double_peak_L60_A5_W5_nx160_neo_hookean_U8_medd_uvarm.inp `
  user=uvarm_medd_bilinear_rough_peel.for interactive

abaqus python extract_rough_peel_odb.py -- `
  --odb rough_peel_nh_u8_medd_uvarm.odb `
  --out results_u7 `
  --prefix rough_peel_nh_u8_medd_uvarm_u7 `
  --target-u 7
```

The original nearest saved frame was `U_y = 7.0010314 mm` (frame 94).  UVARM
only exports the matched damage quantity; Abaqus built-in cohesive damage
controls the mechanics.

## Geometry and boundary conditions

- specimen length: `60 mm`;
- substrate height: `10 mm`;
- peel-arm thickness: `0.8 mm`;
- Gaussian centres: `15 mm` and `45 mm`;
- both Gaussian heights and widths: `5 mm`;
- horizontal precrack: `6 mm`, corresponding to interface arc length
  `6.098045106903265 mm`;
- full mesh: 1,449 nodes, 1,120 CPE4 elements and 144 COH2D4 elements;
- substrate bottom fixed in both directions;
- three peel-grip nodes share the imposed vertical displacement;
- a free-master constraint removes the horizontal rigid-body mode.

Bulk properties are `E = 10000, nu = 0.3` for the substrate and
`E = 2000, nu = 0.3` for the peel arm.  The bilinear cohesive data use
`K_t = K_n = K_p = 200`, `T_max = 5`, and `G_c = 0.4`.

## Runtime closure and provenance

`KDdd/` contains byte-for-byte copies of the seven core modules used for the
adopted run: configuration, mesh parsing, finite-element operators, material
projectors, fixed-damage rebalance and the transient solver.  Some optional
branches remain co-located inside those modules because deleting them without a
new full U7 recomputation would risk changing shared solver behaviour.  No
standalone script or configuration exposing those inactive branches is shipped;
`run_case.py` validates the strict U7 gate before every run.

`provenance.json` records the source revision, dirty-worktree warning, source
paths and SHA256 hashes.  The public package itself contains no 1NN helper,
patterned/flat peel benchmark, manual-release script, analytic-projection
runner, query cloud, ODB, solver cache or temporary log.

## Verification record

Measured final checks on the preparation machine:

- Python source compile: 19/19 files passed;
- unit tests: 9/9 passed in 0.54 s;
- full-config dry-run and strict-gate validation: passed;
- frozen U7 table/metric verification: passed;
- clean-path smoke: passed after copying the package to an isolated system
  temporary directory, generating all three databases there and checking their
  SHA256 values;
- clean-path smoke solver wall time: 0.113 s; complete isolated workflow time
  (generation, full dry-run, hash checks and smoke solve): 3.19 s;
- smoke fixed-damage rebalance: 1/1 accepted, residual
  `1.01e-9 N`;
- full nx160 mesh regeneration: byte-for-byte match to SHA256
  `E14922F2...D430FC58`;
- material database files left in this public directory after verification:
  zero.
