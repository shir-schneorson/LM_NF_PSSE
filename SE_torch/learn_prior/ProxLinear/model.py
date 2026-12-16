"""PyTorch implementation of the unrolled prox-linear net (Sec. III of
Zhang et al., IEEE TSP 2019).

The paper derives, from a Lasso reformulation of the prox-linear PSSE
solver (Algorithm 1 in the paper), the recursion

    u_i^{k+1} = S_eta( W_i^k u_i^k + A_i z + b_i^k )                (6)
    v_{I+1}   = B^u u_I^K + B^z z                                   (5')

where

    z      in R^M       (noisy measurement vector)
    u_i^k  in R^M       (auxiliary variable, inner iter k of outer iter i)
    v      in R^{2N}    (cartesian voltage state, length 2*nb)
    W_i^k  in R^{M x M} (untied between layers in the unrolled net)
    A_i    in R^{M x M} (shared across the K inner steps of outer iter i)
    b_i^k  in R^{M}     (per-step bias)
    B^u    in R^{2N x M},  B^z in R^{2N x M}  (output projection)

Initialisation: ``u_0^0 = 0``; ``u_{i+1}^0 = u_i^K`` between outer iters.

In the paper Fig. 2 the soft-threshold S_eta is used. The text notes
that ReLU is interchangeable and is used as the default in their
experiments; this implementation uses ReLU.

The net has, per outer iter i:
    K matrices W_i^k     (K * M^2 params)
    K biases   b_i^k     (K * M params)
    one matrix A_i       (M^2 params)
plus one global pair (B^u, B^z) of shape (2N, M) for the readout.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ProxLinearOuterBlock(nn.Module):
    """One outer iteration: K inner ISTA-style steps sharing A_i.

    Each inner step computes
        u^{k+1} = activation( W_k @ u^k + A @ z + b_k ).

    The activation is shared across the whole net (configured by the
    parent ``ProxLinearNet``).
    """

    def __init__(
        self,
        M: int,
        K: int,
        activation: str,
    ):
        super().__init__()
        self.M = int(M)
        self.K = int(K)
        self.activation = activation

        # Untied per-step weight matrices and biases, plus a shared A_i,
        # initialised as scaled Gaussians (std 1/sqrt(M)) and zeros.
        std = 1.0 / math.sqrt(self.M)
        self.W = nn.Parameter(torch.randn(self.K, self.M, self.M) * std)
        self.b = nn.Parameter(torch.zeros(self.K, self.M))
        self.A = nn.Parameter(torch.randn(self.M, self.M) * std)

    def _act(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "relu":
            return F.relu(x)
        raise ValueError(f"Unknown activation: {self.activation}")

    def forward(self, u: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Run K inner ISTA-style steps.

        Args
        ----
        u : (batch, M)   carry-over from the previous outer block
                         (zeros for the very first call).
        z : (batch, M)   noisy measurement vector (skip-connected into
                         every inner step).

        Returns
        -------
        u_K : (batch, M) after K steps.
        """
        # Pre-compute A z once per outer block -- it's shared across all
        # K inner steps. Shape: (batch, M).
        Az = z @ self.A.t()
        for k in range(self.K):
            u = self._act(u @ self.W[k].t() + Az + self.b[k])
        return u


class ProxLinearNet(nn.Module):
    """Unrolled prox-linear net for PSSE.

    Parameters
    ----------
    M : int
        Measurement-vector length (paper requires M >= 2*nb for
        observability; we don't enforce it -- the data pipeline does).
    nb : int
        Number of buses; the output state has length 2*nb in cartesian
        coordinates [V_real_1, ..., V_real_nb, V_imag_1, ..., V_imag_nb].
    I : int
        Number of outer iterations (depth of the unrolled solver).
        Paper Fig. 4 uses small values; default ``I=3`` mirrors the
        public reference implementation.
    K : int
        Inner ISTA-style steps per outer iteration. Paper Fig. 2 uses
        ``K=3``; that is the default.
    activation : {"relu"}
        Per-step nonlinearity. The paper uses ReLU by default (last
        paragraph of Sec. III).
    """

    def __init__(
        self,
        M: int,
        nb: int,
        I: int = 3,
        K: int = 3,
        activation: str = "relu",
    ):
        super().__init__()
        if I < 1:
            raise ValueError(f"I must be >= 1; got {I}")
        if K < 1:
            raise ValueError(f"K must be >= 1; got {K}")
        self.M = int(M)
        self.nb = int(nb)
        self.out_dim = 2 * int(nb)
        self.I = int(I)
        self.K = int(K)
        self.activation = activation

        self.blocks = nn.ModuleList(
            [
                _ProxLinearOuterBlock(
                    M=self.M, K=self.K,
                    activation=activation,
                )
                for _ in range(self.I)
            ]
        )

        # Readout: v = B_u u_I^K + B_z z (paper Eq. (5)). `b_out` is a
        # checkpoint parameter that does not enter the forward pass.
        std_out = 1.0 / math.sqrt(self.M)
        self.B_u = nn.Parameter(torch.randn(self.out_dim, self.M) * std_out)
        self.B_z = nn.Parameter(torch.randn(self.out_dim, self.M) * std_out)
        self.b_out = nn.Parameter(torch.zeros(self.out_dim))

    # ------------------------------------------------------------------
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Predict the cartesian voltage vector from the measurement
        vector.

        Args
        ----
        z : (batch, M) noisy measurement vector.

        Returns
        -------
        v_hat : (batch, 2*nb) cartesian voltages, laid out as
                [V_real_1, ..., V_real_nb, V_imag_1, ..., V_imag_nb].
        """
        if z.dim() != 2 or z.shape[1] != self.M:
            raise ValueError(
                f"z must have shape (batch, {self.M}); got {tuple(z.shape)}"
            )
        u = torch.zeros(z.shape[0], self.M,
                        dtype=z.dtype, device=z.device)
        for block in self.blocks:
            u = block(u, z)

        v_hat = u @ self.B_u.t() + z @ self.B_z.t()
        return v_hat

