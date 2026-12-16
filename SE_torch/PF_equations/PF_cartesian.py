import torch
from SE_torch.net_preprocess.compose_measurement import Pi, Qi, Pf, Qf, Vm

def complex_to_real_block(H: torch.Tensor) -> torch.Tensor:
    if not torch.is_complex(H):
        raise TypeError("H must be a complex tensor")

    Hr = H.real
    Hi = H.imag
    top = torch.cat([Hr, -Hi], dim=-1)
    bot = torch.cat([Hi,  Hr], dim=-1)
    return torch.cat([top, bot], dim=-2)


def Hinj(p, q, nb, device=None):
    I = torch.eye(nb, device=device, dtype=torch.complex128)

    # ----- P injections -----
    IPi = I[p.idx]
    outer_eii_Pi = torch.einsum('ik,il->ikl', IPi, IPi)  # (Lp, nb, nb)
    YPi = torch.matmul(outer_eii_Pi, p.Ybu)   # (Lp, nb, nb)
    HPi = 0.5 * (YPi + torch.conj(YPi.transpose(1, 2)))

    # ----- Q injections -----
    IQi = I[q.idx]
    outer_eii_Qi = torch.einsum('ik,il->ikl', IQi, IQi)
    YQi = torch.matmul(outer_eii_Qi, q.Ybu)
    HQi = 0.5j * (YQi - torch.conj(YQi.transpose(1, 2)))

    return torch.cat([HPi, HQi], dim=0)  # (Lp+Lq, nb, nb)


def Hflow(pf, qf, nb, device=None):
    I = torch.eye(nb, device=device, dtype=torch.complex128)

    # ----- P flows -----
    IPi = I[pf.i]
    IPj = I[pf.j]
    eii_P = torch.einsum('ik,il->ikl', IPi, IPi)  # (Lf, nb, nb)
    eij_P = torch.einsum('ik,il->ikl', IPi, IPj)

    ysi_p = pf.ysi.unsqueeze(1).unsqueeze(2)
    yij_p = pf.yij.unsqueeze(1).unsqueeze(2)
    YPij = eii_P * ysi_p + eij_P * yij_p
    HPij = 0.5 * (YPij + torch.conj(YPij.transpose(1, 2)))

    # ----- Q flows -----
    IQi = I[qf.i]
    IQj = I[qf.j]
    eii_Q = torch.einsum('ik,il->ikl', IQi, IQi)
    eij_Q = torch.einsum('ik,il->ikl', IQi, IQj)

    ysi_q = qf.ysi.unsqueeze(1).unsqueeze(2)
    yij_q = qf.yij.unsqueeze(1).unsqueeze(2)
    YQij = eii_Q * ysi_q + eij_Q * yij_q
    HQij = 0.5j * (YQij - torch.conj(YQij.transpose(1, 2)))

    return torch.cat([HPij, HQij], dim=0)


def Hvm(vm, nb, device=None):
    I = torch.eye(nb, device=device, dtype=torch.complex128)
    IVmi = I[vm.i]
    eii_V = torch.einsum('ik,il->ikl', IVmi, IVmi)  # (Lv, nb, nb)
    return eii_V


class H_AC:
    def __init__(self, sys, branch, meas_idx, device='cpu', dtype=torch.float32):
        Pi_idx = torch.as_tensor(meas_idx['Pi_idx'], dtype=torch.bool)
        Qi_idx = torch.as_tensor(meas_idx['Qi_idx'], dtype=torch.bool)
        Pf_idx = torch.as_tensor(meas_idx['Pf_idx'], dtype=torch.bool)
        Qf_idx = torch.as_tensor(meas_idx['Qf_idx'], dtype=torch.bool)
        Vm_idx = torch.as_tensor(meas_idx['Vm_idx'], dtype=torch.bool)

        # build measurement objects
        self.pi = Pi(Pi_idx, sys.Ybus)
        self.qi = Qi(Qi_idx, sys.Ybus)
        self.pf = Pf(Pf_idx, branch)
        self.qf = Qf(Qf_idx, branch)
        self.vm = Vm(Vm_idx, sys.bus)

        self.nb = sys.nb
        self.device = device
        self.dtype = dtype

        # assemble H (complex128)
        Hf = Hflow(self.pf, self.qf, self.nb, device=self.device)
        Hi = Hinj(self.pi, self.qi, self.nb, device=self.device)
        Hv = Hvm(self.vm, self.nb, device=self.device)
        H = torch.cat([Hf, Hi, Hv], dim=0)
        self.H = complex_to_real_block(H).to(dtype=torch.float64)

    def estimate(self, x):
        x = x.to(device=self.device, dtype=torch.float64)
        z_est = (torch.tensordot(self.H, x, dims=([2], [0])) * x).sum(dim=-1)
        return z_est.to(dtype=self.dtype, device=self.device)

    def jacobian(self, x):
        x = x.to(device=self.device, dtype=torch.float64)
        J = 2 * torch.tensordot(self.H, x, dims=([2], [0]))

        return J.to(dtype=self.dtype, device=self.device)
