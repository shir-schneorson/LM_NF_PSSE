# LMNF: Levenberg–Marquardt with Normalizing-Flow Priors for Power System State Estimation

Code for the paper *"Levenberg–Marquardt with Normalizing-Flow Priors for Power
System State Estimation"* (LMNF). It runs the paper's experiments on the IEEE
118-bus system:

* **Figure 1 / Figure 2** — RMSE vs. observability, in-distribution (ID) and
  out-of-distribution (OOD), comparing the generative-prior estimators
  **LMGS**, **LMNF-NLD**, and **LMNF**.
* **Table I** — RMSE and time-to-convergence at observability {0.3, 0.5, 0.7},
  ID and OOD, comparing **ProxNet**, **FLOWER**, **LM**, **LMNF**, **LBFGSNF**.

The repository is self-contained: model weights, operating-point sets and prior
tensors are included.

## Install
```bash
pip install -r requirements.txt
```
Python 3.10+ is required. The default config runs on CPU.

## Run the experiments
```bash
cd SE_torch/analysis
python run_experiments.py --experiment fig-id     # Figure 1  (ID)
python run_experiments.py --experiment fig-ood    # Figure 2  (OOD)
python run_experiments.py --experiment table      # Table I   (ID + OOD)
python run_experiments.py --experiment all        # everything
```
Useful flags: `--num-experiments N` (trials per observability level),
`--seed S` (override the base seed), `--no-show` (save figures without opening a
window), `--verbose`, `--config PATH`.

Outputs are written under `SE_torch/analysis/results/`:
`observability_id/` and `observability_ood/` hold the RMSE-vs-observability
figures (`rmse_vs_observability.png`/`.pdf`) and the results JSON
(`mean_results_by_observability.json`); `table/` holds `table_id_ood.tex` and
the results JSONs in `table/id/` and `table/ood/`. The table is also printed as
text.

Every trial is seeded (`base_seed + trial_index * seed_step`, set in
`configs/experiments.json`), so RMSE values are identical on every run.
Wall-clock times in Table I depend on the hardware.

ProxNet and FLOWER appear only in Table I, so they are built and evaluated only
at the table observability levels. ProxNet uses one model per observability
level; FLOWER uses a single observability-agnostic model.

## Data
`SE_torch/data/` holds:

| File | Contents |
|---|---|
| `id_states.pt` | 4,000 in-distribution operating points, `[4000, 2, 118]` (angle in rad, magnitude in p.u.) |
| `ood_states.pt` | 3,990 out-of-distribution operating points, `[3990, 2, 118]`, same layout |
| `mean_vri.pt`, `std_vri.pt` | per-channel (real, imaginary) normalization of the Cartesian state, shape `[2]` (NF and FM priors) |
| `mean_gaussian_vri.pt`, `cov_vri.pt` | Gaussian model of the Cartesian state, shapes `[236]` and `[236, 236]` (`mean_gaussian_vri.pt`: LMGS; `cov_vri.pt`: LMGS and the FLOWER prior covariance) |
| `mean_gaussian_vam.pt` | mean polar state `[236]` (118 angles, then 118 magnitudes), the initial point of the iterative estimators (LM, LMGS, LMNF, LMNF-NLD, LBFGSNF); FLOWER and ProxNet do not use an initial point |

Each trial draws one operating point from the ID or OOD set and generates noisy
AC measurements from it at the requested observability level.

## Models
`SE_torch/checkpoints/` holds the model weights as PyTorch `state_dict`s:

| File | Model | Config |
|---|---|---|
| `nf.pth` | normalizing-flow prior (LMNF, LMNF-NLD, LBFGSNF) | `analysis/configs/nf.json` |
| `fm.pth` | flow-matching prior (FLOWER) | `analysis/configs/fm.json` |
| `proxnet_obs0.{3,5,7}.pth` | ProxNet, one per observability level | `proxnet` block of `analysis/configs/experiments.json` |

## Repository layout
```
nets/ieee118_186.mat           # IEEE 118-bus network
SE_torch/
  paths.py                     # locations of data, checkpoints and configs
  data_generator.py            # noisy AC measurements from operating points
  utils.py                     # initial point, RMSE
  PF_equations/                # AC measurement model (Cartesian)
  net_preprocess/              # IEEE .mat parsing, measurement composition
  optimizers/
    base_optimizer.py          # common estimator interface
    LM_opt.py                  # Levenberg-Marquardt (LM, LMGS, LMNF, LMNF-NLD)
    FO_se.py                   # L-BFGS estimator (LBFGSNF)
    Flower_se.py               # flow-matching posterior sampler (FLOWER)
    se_loss.py                 # MAP loss functions (data-fit + prior variants)
  learn_prior/
    NF/                        # normalizing-flow model
    FM/                        # flow-matching model
    ProxLinear/                # unrolled prox-linear net (ProxNet)
  checkpoints/                 # model weights (state_dicts)
  data/                        # operating points and prior tensors
  analysis/
    run_experiments.py         # entry point for all experiments
    plotting.py                # RMSE-vs-observability figures
    generate_table.py          # Table I (LaTeX file + printed text table)
    configs/                   # experiments.json, nf.json, fm.json
```

## Citation
If you use this code, please cite the paper (see the accompanying PDF / arXiv
entry).
