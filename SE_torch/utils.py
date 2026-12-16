import os

import torch

from SE_torch.paths import DATA_DIR

def RMSE(T_true: torch.Tensor, V_true: torch.Tensor, T_est: torch.Tensor, V_est: torch.Tensor):
    u_true = V_true.to(dtype=torch.get_default_dtype()) * torch.exp(1j * T_true.to(torch.get_default_dtype()))
    u_est  = V_est.to(dtype=torch.get_default_dtype())  * torch.exp(1j * T_est.to(torch.get_default_dtype()))
    u_true_re = u_true.real
    u_est_re = u_est.real
    u_true_im = u_true.imag
    u_est_im = u_est.imag
    per_bus = (u_est_re - u_true_re).pow(2) + (u_est_im - u_true_im).pow(2)
    rmse_v = per_bus.mean(dim=-1).sqrt().mean()
    return rmse_v


def init_start_point(sys):
    m_NF = torch.load(os.path.join(DATA_DIR, "mean_gaussian_vam.pt")).to(torch.get_default_dtype())
    T = m_NF[:sys.nb]
    V = m_NF[sys.nb:]
    return T, V
