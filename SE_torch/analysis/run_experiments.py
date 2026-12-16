"""Reproduce the LMNF paper's experiments on the IEEE 118-bus system.

Produces the three artifacts of the paper:

  * ``--experiment fig-id``   Figure 1: RMSE vs observability, in-distribution,
                              methods LMGS / LMNF-NLD / LMNF over [0.2 .. 0.8].
  * ``--experiment fig-ood``  Figure 2: same, out-of-distribution.
  * ``--experiment table``    Table I: RMSE and time-to-convergence at
                              observability {0.3, 0.5, 0.7}, ID and OOD,
                              methods ProxNet / FLOWER / LM / LMNF / LBFGSNF.
  * ``--experiment all``      all of the above.

Reproducibility: every trial at every observability level is driven by a fixed
seed (``base_seed + trial_index * seed_step``), which reseeds Python/NumPy/torch
global RNGs and the data generator -- so RMSE curves and table numbers are
identical on every run. Wall-clock times in Table I depend on the hardware.

Method -> estimator mapping (see the paper, Sec. V):
    lm         LM        -- model-only Levenberg-Marquardt (no learned prior)
    lm_gs      LMGS      -- LM with a Gaussian latent prior
    lm_nf      LMNF      -- LM with the full NF-MAP objective (log-det retained)
    lm_nf_nld  LMNF-NLD  -- LMNF with the log-determinant correction dropped
    lbfgs_nf   LBFGSNF   -- L-BFGS on the LMNF objective
    flower     FLOWER    -- flow-matching posterior sampler (mean of
                            n_avg runs of N bridge steps, configs/fm.json)
    proxnet    ProxNet   -- unrolled prox-linear net (one checkpoint per
                            observability level)

ProxNet and FLOWER only appear in Table I, so they are built and evaluated only
at the table observability levels -- never during the figure sweep.
"""

import os
import sys

# Put the repository root first on sys.path so that `import SE_torch` resolves
# to the package in this repository regardless of the working directory or of
# any other `SE_torch` package on PYTHONPATH.
_PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PKG_ROOT in sys.path:
    sys.path.remove(_PKG_ROOT)
sys.path.insert(0, _PKG_ROOT)

import argparse
import json
import random
import time
from copy import deepcopy

import numpy as np
import torch
import tqdm

from SE_torch.data_generator import DataGenerator
from SE_torch.paths import NET_FILE
from SE_torch.net_preprocess.process_net_data import parse_ieee_mat, System, Branch
from SE_torch.utils import init_start_point, RMSE
from SE_torch.optimizers.LM_opt import LMOpt
from SE_torch.optimizers.FO_se import LBFGS_se
from SE_torch.optimizers.Flower_se import FlowerSE
from SE_torch.optimizers.se_loss import SELossCart, SELossCartNFLat, SELossGNCartLat
from SE_torch.learn_prior.ProxLinear.estimator import (
    load_prox_linear_estimator,
    infer_M_for_full_observability,
)

import plotting
import generate_table


HERE = os.path.dirname(os.path.abspath(__file__))

# Which methods feed each artifact.
FIGURE_METHODS = ["lm_gs", "lm_nf_nld", "lm_nf"]
TABLE_METHODS = ["proxnet", "flower", "lm", "lm_nf", "lbfgs_nf"]

# Methods whose estimator does not depend on the observability level (built
# once and reused across the sweep). The rest (`proxnet`, `lbfgs_nf`) are rebuilt
# per level because they either load a per-level checkpoint or rescale by obs.
_OBS_INDEPENDENT = {"lm", "lm_gs", "lm_nf", "lm_nf_nld", "flower"}


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def _resolve(path):
    """Resolve a config path relative to this file's directory."""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(HERE, path))


def _set_seed(seed):
    """Seed every RNG the pipeline draws from (data generator uses global torch RNG)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- #
# Estimator construction (the method registry)
# --------------------------------------------------------------------------- #
def build_estimator(method, cfg, dist_cfg, device, obs_lvl, sys):
    """Construct the estimator callable for a single method at one obs level."""
    nf_name = cfg["nf_model_config_name"]

    if method == "lm":
        return LMOpt(loss_func=SELossCart(), verbose=False)

    if method == "lm_gs":
        return LMOpt(loss_func=SELossGNCartLat(device=device),
                     verbose=False, latent="ss", device=device)

    if method == "lm_nf":
        loss = SELossCartNFLat(nf_model_config_name=nf_name, with_log_det=True,
                               device=device)
        return LMOpt(loss_func=loss, verbose=False, latent="ss", device=device)

    if method == "lm_nf_nld":
        loss = SELossCartNFLat(nf_model_config_name=nf_name, with_log_det=False,
                               device=device)
        return LMOpt(loss_func=loss, verbose=False, latent="ss", device=device)

    if method == "lbfgs_nf":
        return LBFGS_se(prior_config_path=nf_name, use_prior=True, obs_lvl=obs_lvl)

    if method == "flower":
        fm_cfg = _resolve(dist_cfg["fm_config_path"])
        return FlowerSE(fm_config_path=fm_cfg)

    if method == "proxnet":
        prox = cfg["proxnet"]
        ckpt = _resolve(prox["ckpts"][f"{obs_lvl:.1f}"])
        return load_prox_linear_estimator(
            ckpt_path=ckpt, sys=sys,
            M=infer_M_for_full_observability(sys),
            I=int(prox["I"]), K=int(prox["K"]),
            activation=str(prox["activation"]),
            drop_unsampled=bool(prox["drop_unsampled"]),
            high_var_threshold=float(prox["high_var"]),
            device=prox["device"],
        )

    raise ValueError(f"Unknown method '{method}'")


def build_estimators(methods, cfg, dist_cfg, device, obs_lvl, sys, cache):
    """Build all `methods` for one obs level, reusing obs-independent estimators."""
    estimators = {}
    for method in methods:
        if method in _OBS_INDEPENDENT:
            if method not in cache:
                cache[method] = build_estimator(method, cfg, dist_cfg, device, obs_lvl, sys)
            estimators[method] = cache[method]
        else:
            estimators[method] = build_estimator(method, cfg, dist_cfg, device, obs_lvl, sys)
    return estimators


# --------------------------------------------------------------------------- #
# One measurement realization -> one estimate per method
# --------------------------------------------------------------------------- #
def run_trial(sys, branch, data_generator, estimators, is_ood, device, **kwargs):
    """Generate one measurement realization and run every estimator on it."""
    random_flow = "val_ood" if is_ood else "val"
    z, v, meas_idx, agg_meas_idx, h_ac_cart, T_true, V_true, Vc_true = \
        data_generator.generate_measurements(
            sys, branch, random_flow=random_flow, device=device, **kwargs)

    rmse, k, converged, loss, timing = {}, {}, {}, {}, {}
    for name, estimator in estimators.items():
        T0, V0 = init_start_point(sys)
        x0 = torch.concatenate([T0, V0])
        t0 = time.perf_counter()
        # All paper methods operate in cartesian coordinates.
        x_opt, T_opt, V_opt, opt_converged, k_opt, loss_opt, _ = estimator(
            x0, z, v, sys.slk_bus, h_ac_cart, sys.nb)
        dt = time.perf_counter() - t0
        rmse[name] = RMSE(T_true, V_true, T_opt.detach(), V_opt.detach())
        k[name] = k_opt
        converged[name] = opt_converged
        loss[name] = loss_opt
        timing[name] = dt

    # Per-trial summary: rmse, steps, time, loss for each method.
    print()
    for name in estimators:
        print(f"[{name:<12}] rmse={float(rmse[name]):.6f}  "
              f"steps={int(k[name])}  time={timing[name]:.3f}s  "
              f"loss={float(loss[name]):.6f}")
    return rmse, k, converged, loss, timing


# --------------------------------------------------------------------------- #
# Sweep over observability levels
# --------------------------------------------------------------------------- #
def run_sweep(cfg, dist_key, methods, obs_levels, device, num_experiments,
              out_dir, verbose=False):
    """Evaluate `methods` over `obs_levels` for one distribution; write result JSON."""
    dist_cfg = cfg[dist_key]
    is_ood = dist_key == "ood"

    data = parse_ieee_mat(NET_FILE)
    sys = System(data["data"]["system"])
    branch = Branch(sys.branch)

    kwargs = deepcopy(dist_cfg["generator_kwargs"])

    data_generator = DataGenerator()
    base_seed = int(cfg["base_seed"])
    seed_step = int(cfg["seed_step"])

    cache = {}
    stats_by_obs = {}
    for obs_lvl in obs_levels:
        estimators = build_estimators(methods, cfg, dist_cfg, device, obs_lvl, sys, cache)
        kwargs["sample"] = float(obs_lvl)
        acc = {m: {"rmse": [], "k": [], "conv": [], "loss": [], "time": []} for m in methods}

        pbar = tqdm.tqdm(range(num_experiments), desc=f"[{dist_key} obs {obs_lvl:.2f}]")
        for trial_idx in pbar:
            trial_seed = base_seed + trial_idx * seed_step
            _set_seed(trial_seed)

            rmse, k, conv, loss, timing = run_trial(
                sys, branch, data_generator, estimators, is_ood, device, **kwargs)
            for m in methods:
                acc[m]["rmse"].append(float(rmse[m]))
                acc[m]["k"].append(float(k[m]))
                acc[m]["conv"].append(float(conv[m]))
                acc[m]["loss"].append(float(loss[m]))
                acc[m]["time"].append(float(timing[m]))
            if verbose:
                pbar.set_postfix({m: round(acc[m]["rmse"][-1], 6) for m in methods})

        entry = {"num_experiments": int(num_experiments), "optimizers": {}}
        for m in methods:
            r = torch.as_tensor(acc[m]["rmse"], dtype=torch.float32)
            t = torch.as_tensor(acc[m]["time"], dtype=torch.float32)
            kk = torch.as_tensor(acc[m]["k"], dtype=torch.float32)
            cc = torch.as_tensor(acc[m]["conv"], dtype=torch.float32)
            ll = torch.as_tensor(acc[m]["loss"], dtype=torch.float32)
            entry["optimizers"][m] = {
                "rmse_mean": torch.nanmean(r).item() if r.numel() else float("inf"),
                "rmse_std": torch.std(r).item() if r.numel() > 1 else float("nan"),
                "time_mean": torch.nanmean(t).item() if t.numel() else float("nan"),
                "k_mean": torch.nanmean(kk).item() if kk.numel() else float("nan"),
                "conv_mean": torch.nanmean(cc).item() if cc.numel() else 0.0,
                "loss_mean": torch.nanmean(ll).item() if ll.numel() else float("nan"),
                "rmse_trials": [float(x) for x in acc[m]["rmse"]],
                "time_trials": [float(x) for x in acc[m]["time"]],
            }
        stats_by_obs[f"{obs_lvl}"] = entry

    _ensure_dir(out_dir)
    out_json = os.path.join(out_dir, "mean_results_by_observability.json")
    with open(out_json, "w") as f:
        json.dump(stats_by_obs, f, indent=2)
    print(f"[run_experiments] saved results to: {out_json}")
    return stats_by_obs, out_json


# --------------------------------------------------------------------------- #
# Artifact drivers
# --------------------------------------------------------------------------- #
def make_figure(cfg, dist_key, device, num_experiments, show, verbose):
    obs_levels = cfg["observability_levels"]
    out_dir = _resolve(cfg[dist_key]["out_dir"])
    stats, _ = run_sweep(cfg, dist_key, FIGURE_METHODS, obs_levels, device,
                         num_experiments, out_dir, verbose=verbose)
    plotting.plot_rmse_vs_observability(
        stats,
        save_path_png=os.path.join(out_dir, "rmse_vs_observability.png"),
        save_path_pdf=os.path.join(out_dir, "rmse_vs_observability.pdf"),
        methods=FIGURE_METHODS, show=show,
    )
    print(f"[run_experiments] figure ({dist_key.upper()}) written to {out_dir}")


def make_table(cfg, device, num_experiments, verbose):
    obs_levels = cfg["table_observability_levels"]
    results_dir = _resolve(cfg["table_dir"])
    _, id_json = run_sweep(cfg, "id", TABLE_METHODS, obs_levels, device,
                           num_experiments, os.path.join(results_dir, "id"), verbose=verbose)
    _, ood_json = run_sweep(cfg, "ood", TABLE_METHODS, obs_levels, device,
                            num_experiments, os.path.join(results_dir, "ood"), verbose=verbose)
    generate_table.build_table(id_json, ood_json,
                               os.path.join(results_dir, "table_id_ood.tex"))


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=["fig-id", "fig-ood", "table", "all"],
                        default="all", help="Which artifact(s) to produce.")
    parser.add_argument("--config", default="configs/experiments.json",
                        help="Path to the experiment config (default: configs/experiments.json).")
    parser.add_argument("--num-experiments", type=int, default=None,
                        help="Override the number of trials per observability level.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override the base seed.")
    parser.add_argument("--no-show", action="store_true",
                        help="Do not open the figure window (still saves PNG/PDF).")
    parser.add_argument("--verbose", action="store_true",
                        help="Print running per-trial RMSE.")
    args = parser.parse_args()

    torch.set_default_dtype(torch.float32)

    cfg = json.load(open(_resolve(args.config)))
    if args.num_experiments is not None:
        cfg["num_experiments"] = args.num_experiments
    if args.seed is not None:
        cfg["base_seed"] = args.seed
    num_experiments = int(cfg["num_experiments"])

    device = torch.device(cfg["device"])
    torch.set_default_device(device)
    print(f"[run_experiments] device={device} | trials/obs={num_experiments} | "
          f"base_seed={cfg['base_seed']}")

    show = not args.no_show
    if args.experiment in ("fig-id", "all"):
        make_figure(cfg, "id", device, num_experiments, show, args.verbose)
    if args.experiment in ("fig-ood", "all"):
        make_figure(cfg, "ood", device, num_experiments, show, args.verbose)
    if args.experiment in ("table", "all"):
        make_table(cfg, device, num_experiments, args.verbose)


if __name__ == "__main__":
    main()
