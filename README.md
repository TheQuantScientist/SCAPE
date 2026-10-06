# SCAPE

**Sketch-Certified Affine Polynomial Extrapolation for Large-Scale Inexact Fixed-Point Iterations**

SCAPE is a standalone paper on randomized certification for large-scale
inexact fixed-point acceleration. It adds a sketching layer to residual-polynomial
extrapolation: choose coefficients in one sketch, then certify the selected
residual with an independent audit sketch.

The core idea is simple and sharp:

```text
large residual window
        ↓
selection sketch for convex coefficient solve
        ↓
independent audit sketch for post-selection residual certificate
        ↓
nonlinear safeguard / explicit fallback
```

The independence between selection and audit is the paper's main technical
point. It avoids the post-selection bias that appears when the same sketch both
chooses and certifies an extrapolated candidate.

## Files

| Path | Purpose |
| --- | --- |
| `docs/algo2.tex` | Main manuscript |
| `docs/algo2.bib` | BibTeX library |
| `docs/scape_tables.tex` | Mirror of the generated table block for inspection |
| `src/scape_experiments.py` | Reproducible experiment driver |

## Run Experiments

Use all available CPU threads and leave the job running in the background:

```bash
cd /home/nckh2/qa/Algo2
CORES="$(nproc)"
OMP_NUM_THREADS="$CORES" OPENBLAS_NUM_THREADS="$CORES" MKL_NUM_THREADS="$CORES" \
nohup python3 -u src/scape_experiments.py --workers "$CORES" \
  > src/scape_nohup.log 2> src/scape_experiment_error.txt &
echo $! > src/scape_experiment.pid
```

Quick smoke run:

```bash
cd /home/nckh2/qa/Algo2
python3 -u src/scape_experiments.py --fast --workers 4
```

The full run rewrites the generated table block inside `docs/algo2.tex`, mirrors
the same block to `docs/scape_tables.tex`, and writes raw output to
`src/scape_experiment_output.txt`.
