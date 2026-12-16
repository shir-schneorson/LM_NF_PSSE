"""MAP loss functions for LM/L-BFGS state estimation.

Each `SELoss` subclass supplies the residual, objective, and Jacobian of a
data-fit term plus an optional prior term, in either state space or a prior's
latent space. The variants used by the paper are:

  * `SELossCart`        -- data-fit only (model-only LM).
  * `SELossGNCartLat`   -- Gaussian latent prior (LMGS).
  * `SELossCartNFLat`   -- normalizing-flow latent prior; `with_log_det`
                           toggles the change-of-variables term (LMNF vs LMNF-NLD).

The `load_*_prior` helpers build the prior tensors/models from the checkpoints
and normalization stats under `checkpoints/` and `data/`.
"""

import json
import os

from abc import ABC

import torch
from torch.func import jacrev
from SE_torch.paths import CKPT_DIR, CONFIG_DIR, DATA_DIR, NET_FILE
from SE_torch.learn_prior.NF.nf_model import create_voltage_flow, Normalize, _load_topology


NB = 118
SLK_BUS = 68
PRIOR_TOL = 1e-6


def _reduce_GN_prior(m, Q, nb, slk_idx):
    """Drop entry `slk_idx` from a full (2*nb)-dim mean and covariance."""
    d_full = nb * 2
    if m.shape != (d_full,) or Q.shape != (d_full, d_full):
        raise ValueError(
            f"GN prior must be ({d_full},) / ({d_full}, {d_full}); "
            f"got m={tuple(m.shape)}, Q={tuple(Q.shape)}"
        )

    mask = torch.ones(m.shape[0], dtype=torch.bool, device=m.device)
    mask[slk_idx] = False
    return m[mask], Q[mask][:, mask]


def _make_GN_precision_factors(Q_red, tol=1e-6):
    Q_red += torch.eye(Q_red.shape[0]) * tol
    L = torch.linalg.cholesky(Q_red)
    L_inv = torch.linalg.inv(L)
    return L, L_inv


def load_gaussian_model_prior(**kwargs):
    """Return the reduced Gaussian prior mean and the Cholesky factor of its covariance and its inverse.

    The slack bus's imaginary component (index `SLK_BUS + NB`) is dropped.
    """
    device = torch.device(kwargs.get('device', 'cpu'))
    mean_path = os.path.join(DATA_DIR, "mean_gaussian_vri.pt")
    cov_path = os.path.join(DATA_DIR, "cov_vri.pt")
    m = torch.load(mean_path).to(device=device, dtype=torch.get_default_dtype())
    Q = torch.load(cov_path).to(device=device, dtype=torch.get_default_dtype())

    m_red, Q_red = _reduce_GN_prior(m, Q, nb=NB, slk_idx=SLK_BUS + NB)
    L, L_inv = _make_GN_precision_factors(Q_red, tol=PRIOR_TOL)

    return m_red, L, L_inv


def load_nf_model_prior(**kwargs):
    with_log_det = kwargs.get('with_log_det', False)
    nf_config_path = os.path.join(CONFIG_DIR, kwargs['nf_model_config_name'] + '.json')
    nf_model_config = json.load(open(nf_config_path, 'r'))
    device = torch.device(kwargs.get('device', 'cpu'))

    # The smart-mask coupling layers need the network topology (`edge_index`).
    edge_index = _load_topology({'file': NET_FILE})
    flow_model = create_voltage_flow(device=device, edge_index=edge_index, **nf_model_config)
    ckpt_path = os.path.join(CKPT_DIR, nf_model_config['ckpt'])
    flow_model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    flow_model.to(device=device, dtype=torch.get_default_dtype())
    flow_model.eval()
    mean_val = torch.load(os.path.join(DATA_DIR, "mean_vri.pt")).to(device=device, dtype=torch.get_default_dtype())
    std_val = torch.load(os.path.join(DATA_DIR, "std_vri.pt")).to(device=device, dtype=torch.get_default_dtype())
    scaler = Normalize(mean_val, std_val)

    return flow_model, scaler, with_log_det


class LossFunction(ABC):
    def x_init(self, x):
        pass

    def reshape_x(self, x):
        return x

    def encode(self, x):
        return x

    def decode(self, x):
        return x

    def update_params(self, *args):
        pass

    def compute_residuals(self, x):
        raise NotImplementedError

    def compute_f(self, x):
        raise NotImplementedError

    def compute_J(self, x):
        raise NotImplementedError

    def compute_grad(self, x):
        raise NotImplementedError

    def likelihood_loss(self, x):
        raise NotImplementedError

    def prior_loss(self, x):
        raise NotImplementedError


class SELoss(LossFunction):
    def __init__(self, **kwargs):
        super().__init__()
        # Device the loss operates on (default CPU). The LM optimiser moves
        # its own tensors to this same device at the top of `__call__`.
        self.device = torch.device(kwargs.get('device', 'cpu'))
        self.z = None
        self.v = None
        self.R = None
        self.h_ac = None
        self.slk_bus = None
        self.nb = None
        self.norm_H = None
        self.prior_scale = kwargs.get('prior_scale', torch.tensor(1.)).to(
            device=self.device, dtype=torch.get_default_dtype())
        self.ll_scale = kwargs.get("ll_scale", torch.tensor(1.)).to(
            device=self.device, dtype=torch.get_default_dtype())
        self.A = None
        self.B = None

    def x_init(self, x):
        return x.clone().to(torch.get_default_dtype())

    def reshape_x(self, x):
        return self._remove_slack(x)

    def _remove_slack(self, x, dim=0):
        if dim == 0:
            return self.B @ x
        else:
            return x @ self.B.T

    def _insert_zero_at_slack(self, vec, dim=0):
        if dim == 0:
            return self.A @ vec
        else:
            return vec @ self.A.T

    def _build_remove_slack_angle_operator(self, n_full, s=None):
        if s is None:
            s = int(self.slk_bus[0])
        B = torch.eye(n_full, device=self.device)
        B = torch.cat([B[:s], B[s + 1:]], dim=0).to(
            device=self.device, dtype=torch.get_default_dtype())
        return B

    def _build_insert_slack_angle_operator(self):
        return self.B.T

    def se_res(self, x):
        z_est = self.h_ac.estimate(x)
        res = (self.R @ (self.z - z_est)) / self.norm_H
        return torch.sqrt(self.ll_scale) * res

    def se_jacobian(self, x, remove_slack=True):
        J = self.h_ac.jacobian(x)
        J = -(self.R @ J) / self.norm_H[:, None]
        if remove_slack:
            J = self._remove_slack(J, dim=1)
        return torch.sqrt(self.ll_scale) * J

    def se_f(self, x):
        z_est = self.h_ac.estimate(x)
        res_h = self.R @ (self.z - z_est) / self.norm_H
        f_h = .5 * torch.norm(res_h).pow(2)
        return self.ll_scale * f_h

    def compute_residuals(self, x, step=None):
        x = self.update_x(x, step)
        res = self.se_res(x)
        return res

    def compute_f(self, x, step=None):
        x = self.update_x(x, step)
        f_h = self.se_f(x)
        return f_h

    def compute_J(self, x, step=None):
        x = self.update_x(x, step)
        J = self.se_jacobian(x)
        return J

    def compute_grad(self, x, step=None):
        grad = torch.zeros_like(x)
        grad = self._remove_slack(grad)
        return grad

    def likelihood_loss(self, x):
        return self.se_f(x)

    def prior_loss(self, x):
        return torch.tensor(0.)


class SELossCart(SELoss):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.slk_idx_real = None
        self.slk_idx_imag = None
        self.slk_angle = None
        self.u = None

    def update_params(self, *args):
        self.z = args[0].to(self.device)
        self.v = args[1].to(self.device)
        self.R = torch.pinverse(torch.linalg.cholesky(torch.diag(self.v)))
        self.slk_bus = args[2]
        self.h_ac = args[3]
        self.nb = args[4]
        self.norm_H = (args[5].to(self.device) if args[5] is not None
                       else torch.ones_like(self.z))
        self.slk_idx_real = self.slk_bus[0]
        self.slk_idx_imag = self.slk_bus[0] + self.nb

        dev = self.device
        dt = torch.get_default_dtype()
        self.slk_angle = torch.tensor([self.slk_bus[1]],
                                       device=dev, dtype=dt)
        self.slk_mag = torch.tensor([self.slk_bus[2]],
                                      device=dev, dtype=dt)
        self.not_slk = torch.ones(self.nb * 2, device=dev)
        self.not_slk[[self.slk_idx_real, self.slk_idx_imag]] = 0.
        self.u = torch.zeros(self.nb * 2, device=dev)
        self.u[[self.slk_idx_real, self.slk_idx_imag]] = torch.tensor(
            [torch.cos(self.slk_angle), torch.sin(self.slk_angle)],
            device=dev, dtype=dt)
        self.slk_bus = (self.slk_idx_imag, torch.sin(self.slk_angle), torch.cos(self.slk_angle))
        self.B = self._build_remove_slack_angle_operator(self.nb * 2)
        self.B_imag = self._build_remove_slack_angle_operator(self.nb * 2, s=self.slk_idx_imag)
        self.B_real = self._build_remove_slack_angle_operator(self.nb * 2 - 1, s=self.slk_idx_real)
        self.A = self._build_insert_slack_angle_operator()

    def project_x(self, x):
        x_proj = self.not_slk * x + (x.dot(self.u) * self.u)
        return x_proj

    def decode(self, x):
        x = self.project_x(x)
        x_r, x_i = x[:self.nb], x[self.nb:]
        xc = x_r + 1j * x_i
        T, V = xc.angle(), xc.abs()
        x_polar = torch.cat([T, V])
        return x_polar

    def encode(self, x):
        T, V = x[:self.nb], x[self.nb:]
        xc = torch.polar(V, T)
        x_r, x_i = xc.real, xc.imag
        x_cart = torch.cat([x_r, x_i])
        x_cart = self.project_x(x_cart)
        return x_cart

    def update_x(self, x, step):
        if step is not None:
            if len(step) < len(x):
                step = self._insert_zero_at_slack(step)
            x = x + step
        x = self.project_x(x)
        return x


class SELossCartPrior(SELossCart):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.prior_scale = kwargs.get('prior_scale', torch.tensor(1.)).to(torch.get_default_dtype())

    def compute_grad(self, x, step=None):
        x = self.update_x(x, step)
        prior_grad = self.prior_grad(x)
        return prior_grad

    def prior_loss(self, x):
        return self.prior_f(x)


class SELossCartPriorLat(SELossCartPrior):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def encode(self, x):
        T, V = x[:self.nb], x[self.nb:]
        xc = torch.polar(V, T)
        x_r, x_i = xc.real, xc.imag
        x = torch.cat([x_r, x_i])
        x = self.project_x(x)
        return self._encode(x)

    def decode(self, eps):
        x = self._decode(eps)
        x = self.project_x(x)
        x_r, x_i = x[:self.nb], x[self.nb:]
        xc = x_r + 1j * x_i
        T, V = xc.angle(), xc.abs()
        x = torch.cat([T, V])
        return x

    def reshape_x(self, eps):
        return eps

    def update_x(self, eps, step):
        if step is not None:
            eps = eps + step
        return eps

    def compute_residuals(self, eps, step=None):
        eps = self.update_x(eps, step)
        x = self._decode(eps)
        se_res = self.se_res(x)
        se_prior = self.prior_res(eps)
        res = torch.cat([se_res, se_prior], dim=0)
        return res

    def compute_f(self, eps, step=None):
        eps = self.update_x(eps, step)
        x = self._decode(eps)
        se_f = self.se_f(x)
        prior_f = self.prior_f(eps)
        return se_f + prior_f

    def compute_J(self, eps, step=None):
        eps = self.update_x(eps, step)
        x = self._decode(eps)
        se_J = self.se_jacobian(x, remove_slack=False)
        decode_J = jacrev(self._decode)(eps)
        se_decode_J = se_J @ decode_J
        prior_J = self.prior_jacobian(eps)
        J = torch.cat([se_decode_J, prior_J], dim=0)
        return J

    def likelihood_loss(self, eps):
        x = self._decode(eps)
        return self.se_f(x)


class SELossCartNFLat(SELossCartPriorLat):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.flow_model, self.scaler, self.with_log_det = load_nf_model_prior(**kwargs)

    @property
    def _eps_dim(self):
        return 2 * (self.nb - 1)

    def _eps_to_grid(self, eps):
        return eps.reshape(2, self.nb - 1).unsqueeze(0)

    def nf_prior_log_det(self, eps):
        ldj = self.flow_model.log_det_jacobian(self._eps_to_grid(eps))
        return ldj

    def prior_f(self, eps):
        f_prior = 0.5 * torch.norm(eps).pow(2)
        if self.with_log_det:
            f_prior = f_prior + self.nf_prior_log_det(eps)
        return self.prior_scale * f_prior

    def prior_res(self, eps):
        return torch.sqrt(self.prior_scale) * eps

    def prior_jacobian(self, eps):
        J_prior = torch.eye(self._eps_dim)
        return torch.sqrt(self.prior_scale) * J_prior

    def prior_grad(self, eps):
        if self.with_log_det:
            grad_log_det = jacrev(self.nf_prior_log_det)(eps).reshape(-1)
            return self.prior_scale * grad_log_det
        return torch.zeros(self._eps_dim).to(torch.get_default_dtype())

    def _encode(self, x):
        x_non_slack = self.B_real @ self.B_imag @ x        # (2*(nb-1),)
        x_chan = x_non_slack.reshape(2, self.nb - 1)        # (2, nb-1)
        x_norm = self.scaler(x_chan)                        # (2, nb-1)
        eps = self.flow_model.inverse(x_norm.unsqueeze(0))  # (1, 2, nb-1)
        return eps.reshape(-1)

    def _decode(self, eps):
        x_norm, _ = self.flow_model.decode(self._eps_to_grid(eps))
        x_unnorm = self.scaler.inverse(x_norm.squeeze(0))
        x_non_slack = x_unnorm.reshape(-1)
        x_full = self.B_imag.T @ self.B_real.T @ x_non_slack
        x = x_full + self.slk_mag * self.u
        return x


class SELossGNCartLat(SELossCartPriorLat):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.m_red, self.L, self.L_inv = load_gaussian_model_prior(**kwargs)

    def _decode(self, eps):
        x_red = (self.L @ eps) + self.m_red
        x = self.B_imag.T @ x_red
        x = self.not_slk * x + self.slk_mag * self.u
        return x

    def _encode(self, x):
        x_red = self._remove_slack(x)
        eps = self.L_inv @ (x_red - self.m_red)
        return eps

    def prior_res(self, eps):
        return torch.sqrt(self.prior_scale) * eps

    def prior_f(self, eps):
        res = self.prior_res(eps)
        return self.prior_scale * 0.5 * torch.norm(res).pow(2)

    def prior_jacobian(self, eps):
        J_prior = torch.eye(eps.shape[0])
        return torch.sqrt(self.prior_scale) * J_prior

    def prior_grad(self, eps):
        return torch.zeros_like(eps).to(torch.get_default_dtype())
