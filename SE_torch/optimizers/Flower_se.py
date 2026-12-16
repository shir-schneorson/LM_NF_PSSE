"""FLOWER state estimator: flow-matching posterior sampler for PSSE.

Implements the FLOWER solver (Pourya, Bohra & Unser, ICLR 2026) on top of the
flow-matching prior in ``learn_prior/FM``. Each of the ``N`` iterations runs
three steps:

  1. **Extrapolate** the flow to t=1:      ``x_hat_1 = x_t + (1-t) * v(x_t, t)``
  2. **Gaussian proximal / data update** around ``x_hat_1``: solve
     ``(Sigma_t^-1 + H^T H) delta = H^T r`` for the linearized,
     noise-whitened AC model, with the linear-Gaussian precision
     ``Sigma_t^-1 = t^2/(1-t)^2 I + C^-1`` of ``x1 | x_t`` for data
     ``x1 ~ N(mu, C)``.
  3. **Bridge** back onto the interpolation path at ``t+dt``:
     ``x_{t+dt} = (t+dt) * x_tilde + (1-t-dt) * eps``.

State convention (matches the NF prior): the FM model operates on the
**reduced, normalized** Cartesian state of shape ``(2, nb-1)`` -- the slack
bus' real/imag coordinates are dropped (they are fully determined by the
known slack angle and magnitude) and re-inserted at decode time. Because
decode is affine (unnormalize + slack insertion), its Jacobian ``D`` is a
constant matrix computed once per call -- no autodiff in the loop.
"""

import json
import os

import torch

from SE_torch.paths import CKPT_DIR, DATA_DIR
from SE_torch.optimizers.base_optimizer import SEOptimizer
from SE_torch.optimizers.se_loss import _make_GN_precision_factors
from SE_torch.learn_prior.FM.FM import FlowMatching




def _load_fm_from_config(fm_config_path, device, dtype):
    """Build the FM model from its config and load its weights and the
    per-channel normalization statistics, each of shape ``(2, 1)``."""
    cfg = json.load(open(fm_config_path))

    model = FlowMatching(**cfg).to(device=device, dtype=dtype)

    ckpt_path = os.path.join(CKPT_DIR, cfg["ckpt"])
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    m = torch.load(os.path.join(DATA_DIR, "mean_vri.pt")).to(dtype=dtype, device=device)
    s = torch.load(os.path.join(DATA_DIR, "std_vri.pt")).to(dtype=dtype, device=device)
    return model, m.reshape(-1, 1), s.reshape(-1, 1), cfg


class FlowerSE(SEOptimizer):
    """FLOWER posterior sampler as an ``SEOptimizer``-compatible estimator.

    Knobs (``"flower"`` block of the inference config):

    * ``N``       number of bridge steps
    * ``n_avg``   number of runs averaged (posterior mean)

    Noise is drawn from the global torch RNG (reseeded per trial by
    run_experiments). The Step-2 prior uses the data covariance ``C``
    (``cov_vri.pt``, full-state Cartesian, physical units) mapped to the
    normalized reduced FM coordinates; ``prior_tol`` is the diagonal jitter
    added before the Cholesky factorization, as in
    ``se_loss._make_GN_precision_factors``.
    """

    prior_tol = 1e-6

    def __init__(self, fm_config_path):
        super().__init__()

        self.dtype = torch.get_default_dtype()
        self.device = "cpu"

        self.flow_model, self.m_FM, self.std_FM, self._fm_cfg = _load_fm_from_config(
            fm_config_path, self.device, self.dtype
        )

        flower_cfg = self._fm_cfg["flower"]
        self.N = int(flower_cfg["N"])
        self.n_avg = int(flower_cfg["n_avg"])

        self.prior_cov_path = os.path.join(DATA_DIR, "cov_vri.pt")
        self._C_inv = None

    # ----------------------------------------------------------------- helpers

    def _randn(self, shape):
        return torch.randn(shape, dtype=self.dtype, device=self.device)

    def _build_state_maps(self, slk_bus, nb):
        """Precompute the reduced<->full state maps for this system.

        * ``keep_idx``  indices of the 2*(nb-1) non-slack coordinates in the
                        flat ``[real(0..nb-1), imag(0..nb-1)]`` layout.
        * ``u``         unit direction of the (known) slack voltage.
        * ``D``         constant Jacobian of ``_decode``:
                        insertion matrix times the per-coordinate std.
        """
        dev, dt = self.device, self.dtype

        self.nb = int(nb)
        d_red = 2 * (self.nb - 1)

        slk_idx_real = int(slk_bus[0])
        slk_idx_imag = slk_idx_real + self.nb
        slk_angle = torch.tensor(float(slk_bus[1]), device=dev, dtype=dt)
        self.slk_mag = torch.tensor(float(slk_bus[2]), device=dev, dtype=dt)

        self.u = torch.zeros(self.nb * 2, device=dev, dtype=dt)
        self.u[slk_idx_real] = torch.cos(slk_angle)
        self.u[slk_idx_imag] = torch.sin(slk_angle)

        all_idx = torch.arange(self.nb * 2, device=dev)
        self.keep_idx = all_idx[(all_idx != slk_idx_real) & (all_idx != slk_idx_imag)]

        # Per-channel normalization stats flattened to the reduced flat layout.
        std_flat = self.std_FM.expand(2, self.nb - 1).reshape(-1)
        mean_flat = self.m_FM.expand(2, self.nb - 1).reshape(-1)
        self._std_flat = std_flat.to(device=dev, dtype=dt)
        self._mean_flat = mean_flat.to(device=dev, dtype=dt)

        # decode(x_fm) = Insert @ (std * x_fm_flat + mean) + slk_mag * u
        # => constant Jacobian D = Insert @ diag(std).
        D = torch.zeros(self.nb * 2, d_red, device=dev, dtype=dt)
        D[self.keep_idx, torch.arange(d_red, device=dev)] = self._std_flat
        self.D = D

        if self._C_inv is None:
            self._C_inv = self._load_data_precision()

    def _load_data_precision(self):
        """C^-1 for the data covariance C in normalized reduced FM coordinates.

        The stored covariance is over the full Cartesian state in the
        ``[real(0..nb-1), imag(0..nb-1)]`` layout; it is restricted to the
        non-slack coordinates (``Q = C[keep, keep]``), regularized and
        factorized with the same jitter and Cholesky factorization as
        ``se_loss._make_GN_precision_factors`` (``Q + prior_tol * I = L L^T``),
        then mapped to FM coordinates:
        ``C_fm^-1 = S (Q + prior_tol I)^-1 S`` with ``S = diag(std)``.
        """
        C = torch.load(self.prior_cov_path, map_location="cpu").to(torch.float64)
        keep = self.keep_idx.cpu()
        s = self._std_flat.cpu().to(torch.float64)
        _, L_inv = _make_GN_precision_factors(C[keep][:, keep].clone(), tol=self.prior_tol)
        P = L_inv.T @ L_inv
        return (s[:, None] * P * s[None, :]).to(self.device)

    # ------------------------------------------------------- encode / decode

    def _decode(self, x_fm):
        """Normalized reduced state (2, nb-1) -> full Cartesian state (2*nb,)."""
        x_red = self._std_flat * x_fm.reshape(-1) + self._mean_flat
        x_full = torch.zeros(self.nb * 2, device=self.device, dtype=self.dtype)
        x_full = x_full.index_copy(0, self.keep_idx, x_red)
        return x_full + self.slk_mag * self.u

    def _to_polar(self, x):
        x_r, x_i = x[:self.nb], x[self.nb:]
        xc = x_r + 1j * x_i
        return torch.cat([xc.angle(), xc.abs()])

    def _v_pred(self, x_fm, t):
        x = x_fm.unsqueeze(0)
        t_in = torch.tensor([[[t]]], device=self.device, dtype=self.dtype)
        with torch.no_grad():
            v = self.flow_model(x, t_in).squeeze(0)
        return v

    # ----------------------------------------------------- Step 2 closed form

    def _step2(self, x_hat_fm, z, sqrt_v, h_ac, t):
        """Gaussian proximal update on the linearized AC model.

        Solves ``(Sigma_t^-1 + H^T H) delta = H^T r`` around the extrapolated
        point, with ``Sigma_t^-1 = t^2/(1-t)^2 I + C^-1``, the precision of
        x1 | x_t on the path ``x_t = t x1 + (1-t) eps`` when x1 ~ N(mu, C).
        Solved in float64: the precision spans ~10 decades near t = 1.
        """
        x_hat_phys = self._decode(x_hat_fm)
        with torch.no_grad():
            z_est = h_ac.estimate(x_hat_phys)
            J = h_ac.jacobian(x_hat_phys)

        H_eff = (J / sqrt_v.unsqueeze(1)) @ self.D
        r_w = (z - z_est) / sqrt_v

        d64 = torch.float64
        H = H_eff.to(d64)
        a = t * t / max((1.0 - t) ** 2, 1e-30)
        M = self._C_inv + H.T @ H
        M = M + a * torch.eye(M.shape[0], device=M.device, dtype=d64)
        L = torch.linalg.cholesky(0.5 * (M + M.T))
        delta = torch.cholesky_solve((H.T @ r_w.to(d64)).unsqueeze(-1), L).squeeze(-1)
        return x_hat_fm + delta.to(self.dtype).reshape(2, -1)

    # ------------------------------------------------------------ inner loop

    def _single_run(self, z, sqrt_v, h_ac):
        x_t = self._randn((2, self.nb - 1))

        N = self.N
        dt = 1.0 / N
        last_loss = None
        for k in range(N):
            t = k * dt
            # Step 1: extrapolate the flow to t=1.
            v_pred = self._v_pred(x_t, t)
            x_hat_1 = x_t + (1.0 - t) * v_pred

            # Step 2: Gaussian proximal update.
            x_tilde = self._step2(x_hat_1, z, sqrt_v, h_ac, t)

            # Step 3: bridge to t + dt.
            eps = self._randn((2, self.nb - 1))
            x_t = (1.0 - t - dt) * eps + (t + dt) * x_tilde

            with torch.no_grad():
                x_phys = self._decode(x_tilde)
                res = (z - h_ac.estimate(x_phys)) / sqrt_v
                last_loss = 0.5 * torch.norm(res).pow(2).item()

        return x_t, last_loss

    # ---------------------------------------------------------- SEOptimizer

    def __call__(self, x0, z, v, slk_bus, h_ac, nb):
        z = z.to(device=self.device, dtype=self.dtype)
        v = v.to(device=self.device, dtype=self.dtype)
        sqrt_v = torch.sqrt(v.clamp_min(1e-12))

        self._build_state_maps(slk_bus, nb)

        x_fm_acc = torch.zeros((2, self.nb - 1), device=self.device, dtype=self.dtype)
        for run in range(0, self.n_avg):
            x_fm, last_loss = self._single_run(z, sqrt_v, h_ac)
            x_fm_acc = x_fm_acc + x_fm
        x_fm_avg = x_fm_acc / self.n_avg

        x = self._decode(x_fm_avg)
        with torch.no_grad():
            res = (z - h_ac.estimate(x)) / sqrt_v
            loss = 0.5 * torch.norm(res).pow(2).item()
        x_polar = self._to_polar(x)
        T, V = x_polar[:nb], x_polar[nb:]
        return x, T, V, True, self.N, loss, x_fm_avg.detach()
