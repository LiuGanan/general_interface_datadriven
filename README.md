# Reproducibility package for data-driven generalized interfaces

This repository accompanies the manuscript **“Data-driven generalized interfaces at finite deformation: cohesive--membrane coupling and history-dependent damage”**. It contains only the numerical examples used in the manuscript, their run configurations, the material-database generators, and the reference data needed for regression checks.

Public repository: <https://github.com/LiuGanan/general_interface_datadriven>

The three directories intentionally carry case-specific solver snapshots. The published deformation, damage-interface, and peeling results were produced at different stages of development; silently replacing them with one newer solver would not reproduce the reported evidence.

## Manuscript-to-code map

| Directory | Manuscript content | Public reproduction target |
|---|---|---|
| [`program/deformation case`](program/deformation%20case) | Section 4.1; Figs. 3--5 | Finite-interphase versus zero-thickness generalized-interface kinematics for forward/reverse gradients and \(\alpha=0.2,0.5,0.8\). |
| [`program/damage interface case`](program/damage%20interface%20case) | Sections 4.2--4.3; Figs. 6--14 | Exact KD-tree benchmarks, database/mesh studies, and straight/S-shaped interface damage examples. |
| [`program/peel case`](program/peel%20case) | Section 4.4; Figs. 15--19 | Double-Gaussian rough-interface peeling over the validated window \(0<U_y\leq 7\,\mathrm{mm}\). |

Each case README gives three levels of execution:

1. **configuration/dry-run check** -- verifies paths and parameters without solving;
2. **smoke test** -- runs a deterministic reduced problem on a laptop;
3. **manuscript run** -- regenerates or loads the full databases and executes the reported discretization.

A smoke test verifies installation and code-path integrity; it is not numerical evidence for the full manuscript result.

## Environment

The frozen Windows reference environment used Python 3.13.7 with NumPy 2.3.3, SciPy 1.16.2, pandas 2.3.3, and Matplotlib 3.10.7. Create an isolated environment from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

MATLAB and Abaqus are optional: they are needed only to rebuild the legacy database/finite-element reference artifacts explicitly identified in the case READMEs. Pre-extracted reference tables are included so that the Python data-driven calculations do not require an Abaqus licence.

## Data policy

Material databases are deterministic generated artifacts and **no material-dataset file is committed**, including reduced smoke databases. In particular, the peeling cohesive database is approximately 265 MiB, exceeding GitHub's 100 MiB limit for an ordinary Git object. The repository therefore contains:

- the generator and complete full/smoke configurations;
- metadata, expected row counts, and SHA-256 checksums;
- deterministic smoke/full profiles that generate their data locally;
- commands to regenerate each full database locally.

Small CSV tables retained under `reference/` or figure-data directories are solver/reference outputs used for numerical and plotting regression; they are not material databases. No download command points to a placeholder asset. A future release asset must be added together with its real URL and checksum.

## Scientific-integrity notes

- The adopted peeling validation stops at \(U_y=7\,\mathrm{mm}\). A numerically accepted \(U_y=8\,\mathrm{mm}\) continuation entered an incorrect physical branch and is not presented as validation.
- The reverse-gradient deformation figure used a disclosed affine vertical display alignment. Raw solver coordinates, transformation parameters, and the untransformed plotting path are retained separately. Display-aligned coordinates must not be used for quantitative error claims.
- The reverse-gradient \(\alpha=0.2\) historical run did not converge at every requested load level. Its status is recorded rather than silently relabelled as a fully converged run.
- The three Figure 6 timing series do not share one physical parameter set: the KDDD, legacy MATLAB, and Abaqus records are retained only as explicitly documented engineering timing context.
- Exact nearest-neighbour benchmarks use `scipy.spatial.cKDTree.query` with `k=1` and `eps=0`; the peeling production projector additionally uses local regression around exact KD-tree candidates and must not be described as strict 1NN.

## Repository verification

After cloning, run:

```powershell
.\.venv\Scripts\python.exe verify_package.py
.\.venv\Scripts\python.exe -m compileall -q program
```

Then follow the commands in each case README. `verify_package.py` checks required reviewer entry points, parses every JSON configuration, rejects machine-specific absolute paths in operational configs, rejects Abaqus binary products, enforces GitHub's single-file size boundary, and verifies the tracked SHA-256 manifest when present.

The publication snapshot was checked with all three package audits and smoke solvers, six deformation dry-runs, exact-KD and database-convergence smoke benchmarks, deterministic mesh/database-generator tests, and frozen numerical/figure regressions. The six full deformation runs, ten full damage-interface runs, approximately 67-minute full U7 peel run, MATLAB timing jobs, and Abaqus jobs were not recomputed during packaging; the supplied full configurations and generators are the reviewer entry points for those expensive runs.

## Method and implementation references

- Kirchdoerfer, T. and Ortiz, M. (2016), “Data-driven computational mechanics,” *Computer Methods in Applied Mechanics and Engineering* 304, 81--101. <https://doi.org/10.1016/j.cma.2016.02.001>
- SciPy documentation, `scipy.spatial.cKDTree` and `query`: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html>
- GitHub documentation, file-size limits and release/LFS alternatives: <https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github>

## Licence

No software licence has yet been selected by the authors. Public visibility permits inspection and manuscript review but does not by itself grant reuse rights. Add an author-approved licence before advertising broader reuse.
