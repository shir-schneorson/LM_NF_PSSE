"""First-order state-estimation solver used as a baseline in the paper.

``LBFGS_se`` is the **LBFGSNF** baseline of Table I: L-BFGS over the latent
code of the normalizing-flow prior, minimizing a weighted latent-space NF-MAP
objective (see the class docstring for the weights).
"""

import numpy as np
import torch
from torch.optim import LBFGS
from tqdm import tqdm

from SE_torch.optimizers.base_optimizer import SEOptimizer
from SE_torch.optimizers.se_loss import SELossCartNFLat


class LBFGS_se(SEOptimizer):
    """L-BFGS state estimator over the NF latent code (LBFGSNF baseline).

    The loss is ``SELossCartNFLat`` with the log-determinant term, i.e.
    ``ll_scale * f_meas(decode(eps)) + prior_scale * f_prior(eps)``, with

        ll_scale    = log2(e) / (726 * obs_lvl)
        prior_scale = log2(e) / 234

    The likelihood-to-prior weight ratio is therefore ``234 / (726 * obs_lvl)``.
    The ``lm_nf`` (LMNF) method in ``run_experiments.py`` uses
    ``SELossCartNFLat`` with the default unit weights (``ll_scale = prior_scale
    = 1``), so the two methods minimize differently weighted objectives.

    L-BFGS uses a strong-Wolfe line search with ``max_iter=3`` inner iterations
    per outer step, for at most ``self.max_iter`` outer steps; it stops when the
    relative decrease of the loss lies in ``[0, self.tol]``.

    ``__call__`` returns ``(x, T, V, converged, it, loss, all_x)`` following the
    estimator contract of ``run_experiments.py``; ``all_x`` holds only the
    initial state ``x0``.
    """

    def __init__(self, **kwargs):
        super(LBFGS_se, self).__init__(**kwargs)
        self.tol = 1e-10
        self.max_iter = 200
        obs_lvl = float(kwargs['obs_lvl'])
        self.loss_func = SELossCartNFLat(
            nf_model_config_name=kwargs['prior_config_path'],
            with_log_det=True,
            prior_scale=torch.tensor(np.log2(np.exp(1)) / 234.).to(torch.get_default_dtype()),
            ll_scale=torch.tensor(np.log2(np.exp(1)) / (obs_lvl * 726)).to(torch.get_default_dtype()),
        )

    def __call__(self, x0, z, v, slk_bus, h_ac, nb):
        x = x0.clone().detach().to(torch.get_default_dtype())
        all_x = [x.clone().detach()]

        self.loss_func.update_params(z, v, slk_bus, h_ac, nb, None)

        x_enc = self.loss_func.encode(x).detach()
        x_enc.requires_grad = True

        optimizer = LBFGS([x_enc], line_search_fn='strong_wolfe', max_iter=3)

        def closure():
            optimizer.zero_grad()
            loss_c = self.loss_func.compute_f(x_enc)
            loss_c.backward()
            return loss_c

        converged = False
        it = 0
        with torch.no_grad():
            loss_prev = self.loss_func.compute_f(x_enc).item()
        x_enc_prev = x_enc.clone()
        pbar = tqdm(range(self.max_iter), desc='Optimizing with LBFGS', disable=True, leave=True, colour='green',
                    postfix={'loss': f"{loss_prev:.4f}"})
        for it in pbar:
            optimizer.step(closure)
            with torch.no_grad():
                loss = self.loss_func.compute_f(x_enc)

            delta_f = (loss_prev - loss.item()) / abs(loss_prev)
            delta_x = torch.norm(x_enc - x_enc_prev).item()
            if 0 <= delta_f <= self.tol:
                converged = True
                pbar.set_postfix(ftol=f"{delta_f:.4e}", xtol=f"{delta_x:.4e}", loss=f"{loss.item():.4f}")
                break
            loss_prev = loss.item()
            x_enc_prev = x_enc.clone()
            pbar.set_postfix(ftol=f"{delta_f:.4e}", xtol=f"{delta_x:.4e}", loss=f"{loss.item():.4f}")
        x = self.loss_func.decode(x_enc.detach())
        T, V = x[:nb], x[nb:]

        return x, T, V, converged, it, loss.item(), all_x
