import torch


class Pi:
    def __init__(self, Pi_idx, Ybu):
        self.idx = Pi_idx
        self.Ybu = Ybu


class Qi:
    def __init__(self, Qi_idx, Ybu):
        self.idx = Qi_idx
        self.Ybu = Ybu


class Pf:
    def __init__(self, Pf_idx, bra):
        self.idx = Pf_idx
        self.i = bra.i[self.idx].int()
        self.j = bra.j[self.idx].int()
        self.yij = bra.yij[self.idx]
        self.ysi = bra.ysi[self.idx]


class Qf:
    def __init__(self, Qf_idx, bra):
        self.idx = Qf_idx
        self.i = bra.i[self.idx].int()
        self.j = bra.j[self.idx].int()
        self.yij = bra.yij[self.idx]
        self.ysi = bra.ysi[self.idx]


class Vm:
    def __init__(self, Vm_idx, bus_data):
        self.idx = Vm_idx
        self.i = torch.tensor(bus_data.loc[self.idx.numpy(), 'idx_bus'].values).int()
