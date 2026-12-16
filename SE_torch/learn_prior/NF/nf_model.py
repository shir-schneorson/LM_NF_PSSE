import torch
import torch.nn as nn
import torch.nn.functional as F


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super(Normalize, self).__init__()
        self.mean = mean
        self.std = std

    def forward(self, x):
        x_t = x.permute(*torch.arange(x.ndim - 1, -1, -1))
        x_t_scaled = ((x_t - self.mean) / self.std)
        return x_t_scaled.permute(*torch.arange(x_t_scaled.ndim - 1, -1, -1))

    def inverse(self, x_norm):
        x_t = x_norm.permute(*torch.arange(x_norm.ndim - 1, -1, -1))
        x_t_unscaled = (x_t * self.std) + self.mean
        return x_t_unscaled.permute(*torch.arange(x_t_unscaled.ndim - 1, -1, -1))


def _load_topology(config):
    from SE_torch.net_preprocess.process_net_data import (
        parse_ieee_mat, System, Branch,
    )

    parsed = parse_ieee_mat(config['file'])
    sys = System(parsed['data']['system'])
    branch = Branch(sys.branch)

    slk_bus = int(sys.slk_bus[0])
    nb = int(sys.nb)

    src = branch.i.to(torch.long)
    dst = branch.j.to(torch.long)
    keep = (src != dst) & (src != slk_bus) & (dst != slk_bus)
    src, dst = src[keep], dst[keep]

    shift = (torch.arange(nb) > slk_bus).to(torch.long)
    src = src - shift[src]
    dst = dst - shift[dst]
    edge_index = torch.stack([src, dst], dim=0)

    return edge_index


class VoltageFlow(nn.Module):

    def __init__(self, flows):
        """
        Inputs:
            flows - A list of coupling layers (each a nn.Module) applied in sequence.
        """
        super().__init__()
        self.flows = nn.ModuleList(flows)

    @property
    def device(self):
        return next(self.parameters()).device

    def encode(self, imgs):
        # Map a batch of states to the latent representation z and the ldj of the transformations
        z, ldj = imgs, torch.zeros(imgs.shape[0], device=self.device)
        for flow in self.flows:
            z, ldj = flow(z, ldj, reverse=False)
        return z, ldj

    def decode(self, z):
        # Map a batch of latents back to states, with the ldj of the inverse transformations
        imag, ldj = z, torch.zeros(z.shape[0], device=self.device)
        for flow in reversed(self.flows):
            imag, ldj = flow(imag, ldj, reverse=True)
        return imag, ldj

    def inverse(self, imgs):
        z, _ = self.encode(imgs)
        return z

    def log_det_jacobian(self, eps):
        _, ldj = self.decode(eps)
        return ldj


class CouplingLayer(nn.Module):
    S_FAC_MAX = 1.5

    def __init__(self, network, mask, c_in):

        super().__init__()
        self.network = network
        self.scaling_factor = nn.Parameter(torch.full((c_in,), -1.0))
        self.register_buffer('mask', mask)

    def forward(self, z, ldj, reverse=False):
        z_in = z * self.mask
        nn_out = self.network(z_in)
        s, t = nn_out.chunk(2, dim=1)

        s_fac = self.scaling_factor.exp().clamp_max(self.S_FAC_MAX).view(1, -1, 1)
        s = torch.tanh(s / s_fac) * s_fac

        s = s * (1 - self.mask)
        t = t * (1 - self.mask)

        if not reverse:
            z = (z + t) * torch.exp(s)
            ldj += s.sum(dim=[1, 2])
        else:
            z = (z * torch.exp(-s)) - t
            ldj -= s.sum(dim=[1, 2])

        return z, ldj


def _build_adjacency(h, edge_index):
    A = torch.zeros(h, h, dtype=torch.get_default_dtype())
    ei = torch.as_tensor(edge_index, dtype=torch.long)
    src, dst = ei[0], ei[1]
    keep = src != dst
    src, dst = src[keep], dst[keep]
    A[src, dst] = 1.0
    A[dst, src] = 1.0
    return A


def create_smart_bus_mask(h, i, edge_index, invert=False):
    A = _build_adjacency(h, edge_index)
    half = h // 2

    deg = A.sum(dim=1)
    L = torch.diag(deg) - A
    _, eigvecs = torch.linalg.eigh(L)
    nontrivial_rank = min((i // 2) + 1, h - 1)
    v = eigvecs[:, nontrivial_rank]
    order = torch.argsort(v, descending=True)
    mask = torch.zeros(h, dtype=torch.float32)
    mask[order[:half]] = 1.0

    mask = mask.view(1, 1, h)
    if invert:
        mask = 1.0 - mask
    return mask


def create_channel_mask(c_in, invert=False):
    mask = torch.cat([torch.ones(c_in//2, dtype=torch.float32),
                      torch.zeros(c_in-c_in//2, dtype=torch.float32)])
    mask = mask.view(1, c_in, 1)
    if invert:
        mask = 1 - mask
    return mask


class ConcatELU(nn.Module):
    def forward(self, x):
        return torch.cat([F.gelu(x), F.gelu(-x)], dim=1)


def _spec_norm(linear):
    return nn.utils.parametrizations.spectral_norm(linear)


class GatedLinear(nn.Module):
    def __init__(self, d_in, d_hidden):
        super().__init__()
        self.net = nn.Sequential(
            ConcatELU(),
            _spec_norm(nn.Linear(2 * d_in, d_hidden)),
            ConcatELU(),
            _spec_norm(nn.Linear(2 * d_hidden, 2 * d_in)),
        )

    def forward(self, x):
        out = self.net(x)
        val, gate = out.chunk(2, dim=-1)
        return x + val * torch.sigmoid(gate)


class GatedMLP(nn.Module):
    def __init__(self, c_in, h, c_hidden, num_layers):
        super().__init__()
        c_out = 2 * c_in
        self.c_in = c_in
        self.c_out = c_out
        self.h = h
        in_dim = c_in * h
        out_dim = c_out * h

        layers = [_spec_norm(nn.Linear(in_dim, c_hidden))]
        for _ in range(num_layers):
            layers += [GatedLinear(c_hidden, c_hidden)]

        layers += [ConcatELU(),
                   nn.Linear(2 * c_hidden, out_dim)]
        self.nn = nn.Sequential(*layers)

        self.nn[-1].weight.data.zero_()
        self.nn[-1].bias.data.zero_()

    def forward(self, x):
        B = x.shape[0]
        x_flat = x.reshape(B, -1)
        out = self.nn(x_flat)
        return out.reshape(B, self.c_out, self.h)


def create_voltage_flow(device, **kwargs):
    c_hidden = kwargs["c_hidden"]
    c_in = kwargs.get("c_in", 2)
    h = kwargs["h"]
    num_layers = kwargs["num_layers"]
    mlp_depth = kwargs["mlp_depth"]
    edge_index = kwargs["edge_index"]

    flow_layers = []
    for i in range(num_layers):
        flow_layers += [CouplingLayer(network=GatedMLP(c_in=c_in, h=h,
                                                      c_hidden=c_hidden,
                                                      num_layers=mlp_depth),
                                      mask=create_smart_bus_mask(h=h, i=i,
                                                                 edge_index=edge_index,
                                                                 invert=(i % 2 == 1)),
                                      c_in=c_in)]
        # Channel-axis coupling: real <-> imag, conditioner is still MLP
        flow_layers += [CouplingLayer(network=GatedMLP(c_in=c_in, h=h,
                                                      c_hidden=c_hidden,
                                                      num_layers=mlp_depth),
                                      mask=create_channel_mask(c_in=c_in, invert=(i % 2 == 1)),
                                      c_in=c_in)]

    flow_model = VoltageFlow(flow_layers).to(device)
    return flow_model
