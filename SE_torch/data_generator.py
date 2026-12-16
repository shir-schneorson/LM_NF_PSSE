"""Synthetic PSSE data generation.

`DataGenerator` produces (a) ground-truth voltage states sampled from a
precomputed operating-point pool and (b) noisy AC measurements at a chosen
observability level. `generate_measurements` returns the measurement vector `z`,
its per-entry variances, the measurement index masks, the cartesian
measurement model, and the ground-truth state. Observability is controlled by
a random subset of each measurement type (fraction `sample`); unsampled entries
are assigned a high variance. Noise variances are type-dependent.
"""

import os

import torch

from SE_torch.paths import DATA_DIR
from SE_torch.PF_equations.PF_cartesian import H_AC as H_AC_cartesian


def aggregate_meas_idx(meas_idx: dict, meas_types: list[str]):
    agg_meas_idx = {}
    last_idx = 0

    for k in meas_types:
        v = torch.nonzero(meas_idx[f"{k}_idx"], as_tuple=False).view(-1).to(torch.long)
        agg_meas_idx[k] = torch.arange(
            last_idx, last_idx + v.numel(), dtype=torch.long
        )
        last_idx += v.numel()

    return agg_meas_idx


class DataGenerator:
    def __init__(self, device: str | torch.device | None = None):
        self.device = self._normalize_device(device)
        self.val_data = None
        self.used_idx = []

    @staticmethod
    def _normalize_device(device: str | torch.device | None) -> torch.device:
        if device is None:
            return torch.device("cpu")
        d = torch.device(device)
        if d.type == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        if d.type == "mps":
            mps_ok = bool(torch.backends.mps.is_built()) and bool(torch.backends.mps.is_available())
            if not mps_ok:
                return torch.device("cpu")
        return d

    def load_val_data(self, ood=False):
        fname = "ood_states.pt" if ood else "id_states.pt"
        self.val_data = torch.load(os.path.join(DATA_DIR, fname), weights_only=False, map_location="cpu")

    def sample(self, num_samples=1, random_flow='val'):
        if random_flow not in ('val', 'val_ood'):
            raise ValueError(f"random_flow must be 'val' or 'val_ood', got {random_flow!r}")
        if self.val_data is None:
            self.load_val_data(ood=random_flow == 'val_ood')
        n_rows = self.val_data.shape[0]
        row_idx = torch.randint(low=0, high=n_rows, size=(num_samples,), device=self.device)
        while row_idx in self.used_idx:
            row_idx = torch.randint(low=0, high=n_rows, size=(num_samples,), device=self.device)
        self.used_idx.append(row_idx)
        vam = self.val_data[row_idx].squeeze(0)
        T, V = vam[0].view(-1), vam[1].view(-1)
        return T, V

    def generate_measurements(self, sys, branch, random_flow='val', device=torch.device("cpu"), **kwargs):
        dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        T_true, V_true = self.sample(random_flow=random_flow)
        sys.slk_bus = (sys.slk_bus[0], T_true[sys.slk_bus[0]], V_true[sys.slk_bus[0]])
        eff_device = self._normalize_device(device if device is not None else self.device)

        T_true = T_true.to(device=eff_device, dtype=torch.get_default_dtype())
        V_true = V_true.to(device=eff_device, dtype=torch.get_default_dtype())
        vc = torch.polar(V_true, T_true)
        Vc_true = torch.cat([vc.real, vc.imag], dim=-1)

        p = max(0.0, min(1.0, float(kwargs.get("sample", 1.0))))

        def _bernoulli_mask(n: int, p: float) -> torch.Tensor:
            indexes = torch.randperm(n)[:int(n * p) + 1]
            ber_mask = torch.isin(torch.arange(n), indexes)
            return ber_mask.to(torch.bool)

        bus_mask_all = torch.ones(len(sys.bus), device=eff_device, dtype=torch.bool)
        half = len(branch.i) // 2
        PQf_mask = torch.cat(
            [torch.ones(half, device=eff_device), torch.zeros(half, device=eff_device)],
            dim=0
        ).to(torch.bool)
        meas_idx = {
            "Pf_idx": PQf_mask,
            "Qf_idx": PQf_mask,
            "Pi_idx": bus_mask_all,
            "Qi_idx": bus_mask_all,
            "Vm_idx": bus_mask_all,
        }

        meas_types = ["Pf", "Qf", "Pi", "Qi", "Vm"]
        agg_meas_idx = aggregate_meas_idx(meas_idx, meas_types)

        pieces = []
        for mtype in meas_types:
            count = len(agg_meas_idx[mtype])
            sigma2 = float(kwargs.get(f"{mtype}_noise", 1.0))
            pieces.append(torch.full((count,), sigma2, device=eff_device))
        var = torch.cat(pieces, dim=0)

        # One Bernoulli draw per P/Q pair (shared by Pf/Qf and Pi/Qi) and one for Vm.
        sample_pieces = []
        for mtype in ("Pf", "Pi", "Vm"):
            count = int(meas_idx[f"{mtype}_idx"].sum().item())
            samp = _bernoulli_mask(count, p)
            sample_pieces.append(samp)
            if mtype != "Vm":
                sample_pieces.append(samp)

        sample = torch.cat(sample_pieces, dim=0).to(torch.int)
        var = (var * sample) + (1 - sample) * 10.
        noise = torch.randn(*var.shape, dtype=torch.get_default_dtype()) * torch.sqrt(var)

        torch.set_default_dtype(dtype)
        h_ac_cart = H_AC_cartesian(sys, branch, meas_idx)

        z = torch.as_tensor(h_ac_cart.estimate(Vc_true), device=eff_device)
        var = var.to(dtype=torch.get_default_dtype())
        noise = noise.to(dtype=torch.get_default_dtype())
        z = z + noise
        return z, var, meas_idx, agg_meas_idx, h_ac_cart, T_true, V_true, Vc_true
