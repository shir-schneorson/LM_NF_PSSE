"""Inference-time adapter for a trained `ProxLinearNet`.

Follows the estimator contract consumed by
``SE_torch/analysis/run_experiments.py``:

    x, T, V, converged, k, loss, all_x = estimator(
        x0, z, v, slk_bus, h_ac, nb
    )

The prox-linear net is a one-shot regressor on the full-length
measurement vector `z`. `slk_bus` is used to re-anchor the predicted
slack-bus angle (the model regresses cartesian without a slack-angle
prior); `x0` is accepted for API parity and ignored at inference.

See ``SE_torch/learn_prior/ProxLinear/model.py`` for the model
architecture (Zhang et al., IEEE TSP 2019, Sec. III).
"""

from __future__ import annotations

import torch

from SE_torch.learn_prior.ProxLinear.model import ProxLinearNet


class ProxLinearEstimator:
    """Wrap a trained `ProxLinearNet` so it can be benchmarked alongside
    iterative LM optimisers.

    Parameters
    ----------
    model : a `ProxLinearNet` whose ``M`` and ``nb`` match the system
            being benchmarked.
    device : torch device for the forward pass.
    drop_unsampled : if True, every entry of `z` whose corresponding
            variance `v` is at or above `high_var_threshold` is
            hard-zeroed before the model forward pass.
    high_var_threshold : threshold on the per-slot variance above
            which a slot is treated as "unobserved". Only used when
            `drop_unsampled=True`.

    The constructor calls ``model.eval()`` so any normalisation layers
    use their stored statistics and dropout is disabled.
    """

    def __init__(
        self,
        model: ProxLinearNet,
        device: str | torch.device = "cpu",
        drop_unsampled: bool = False,
        high_var_threshold: float = 5.0,
    ):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.M = int(model.M)
        self.nb = int(model.nb)
        self.drop_unsampled = bool(drop_unsampled)
        self.high_var_threshold = float(high_var_threshold)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def __call__(self, x0, z, v, slk_bus, h_ac, nb):
        if int(nb) != self.nb:
            raise ValueError(
                f"ProxLinearEstimator was trained for nb={self.nb}; "
                f"got nb={nb}."
            )

        z_in = z.detach().to(dtype=torch.get_default_dtype(),
                             device=self.device).reshape(self.M)
        v_use = v.detach().to(dtype=torch.get_default_dtype(),
                              device=self.device).reshape(self.M)

        # Zero every slot whose variance marks it as unobserved
        # (>= self.high_var_threshold).
        if self.drop_unsampled:
            mask = (v_use < self.high_var_threshold).to(z_in.dtype)
            z_in = z_in * mask

        z_batched = z_in.reshape(1, self.M)
        v_hat = self.model(z_batched)[0]                  # (2*nb,)
        V_re = v_hat[: self.nb].detach().cpu()
        V_im = v_hat[self.nb :].detach().cpu()
        V_complex = torch.complex(V_re, V_im)
        # Polar conversion for the SE harness, which packs the state
        # vector as [T; V].
        T_pred = V_complex.angle()
        V_pred = V_complex.abs()

        # Re-anchor the slack-bus angle to the system's known slack
        # value. The model regresses cartesian without an explicit
        # slack convention, so the unconstrained prediction is
        # rotated by an arbitrary global phase; re-anchoring fixes it.
        s_idx = int(slk_bus[0])
        s_ang = float(slk_bus[1])
        delta = s_ang - float(T_pred[s_idx].item())
        T_pred = T_pred + delta

        # Loss reported to the harness: 0.5 * ||z - h(x)||^2 on the
        # cartesian state in the layout expected by `h_ac.estimate`
        # ([V_real, V_imag]).
        x_complex = torch.polar(V_pred, T_pred)
        x_ri = torch.cat([x_complex.real, x_complex.imag], dim=0)
        z_cpu = z.detach().cpu().to(torch.get_default_dtype())
        loss = 0.5 * torch.norm(z_cpu - h_ac.estimate(x_ri)).pow(2)
        loss_val = float(loss.item())

        # SE harness state vector: [T; V].
        x_pred = torch.cat([T_pred, V_pred], dim=0)

        # One-shot estimator -- `converged=True`, single `iteration`,
        # no trajectory.
        return x_pred, T_pred, V_pred, True, 1, loss_val, None


# ----------------------------------------------------------------------
# helper: build a ProxLinearEstimator from a checkpoint
# ----------------------------------------------------------------------
def load_prox_linear_estimator(
    ckpt_path: str,
    sys,
    M: int,
    I: int = 4,
    K: int = 3,
    activation: str = "relu",
    drop_unsampled: bool = True,
    high_var_threshold: float = 10.0,
    device: str | torch.device = "cpu",
) -> ProxLinearEstimator:
    """Instantiate `ProxLinearNet`, load weights from a checkpoint, and
    wrap it in a `ProxLinearEstimator`.

    The checkpoint is a bare state_dict; the architecture kwargs must
    match its parameter shapes.

    With ``drop_unsampled=True`` the estimator zeroes every `z` slot
    whose variance ``v >= high_var_threshold`` before the forward pass.
    """
    model = ProxLinearNet(
        M=int(M),
        nb=int(sys.nb),
        I=int(I),
        K=int(K),
        activation=str(activation),
    )

    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    return ProxLinearEstimator(
        model=model, device=device,
        drop_unsampled=drop_unsampled,
        high_var_threshold=high_var_threshold,
    )


# ----------------------------------------------------------------------
# helper: the measurement vector length `M` the trained model expects.
# ----------------------------------------------------------------------
def infer_M_for_full_observability(sys) -> int:
    """Pf and Qf on the forward branches, Pi/Qi/Vm on every bus."""
    nb = int(sys.nb)
    nbr = int(sys.nbr)
    # Pf(nbr) + Qf(nbr) + Pi(nb) + Qi(nb) + Vm(nb).
    return 2 * nbr + 3 * nb
