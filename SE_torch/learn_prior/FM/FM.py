"""
Flow-matching prior network.

State convention
----------------
The FM prior operates on the **reduced** Cartesian state: the slack bus'
real and imaginary coordinates are removed before the network ever sees
the data, so samples have shape ``(2, nb-1)`` -- for IEEE-118 that is
``(2, 117)``, i.e. ``in_features = 234``. The slack voltage is fully
determined (fixed angle and magnitude), so it is re-inserted at decode
time by the caller (see ``optimizers/Flower_se.py``); modelling it would
only waste capacity on a degenerate coordinate.

Network architecture
--------------------
Residual MLP with AdaLN-zero time conditioning and gated-MLP blocks:

    x_in   -> Linear -> hidden h_0
    t      -> sinusoidal Fourier embed -> 2-layer MLP (act) -> t_emb
    h_k+1  =  Block_k(h_k, t_emb)                   (k = 0..N-1, residual)
    v_hat  = Linear(mod(LayerNorm(h_N), t_emb))    (zero-init)

``act`` is the configurable activation (``activation`` kwarg); the shipped
config ``analysis/configs/fm.json`` uses GELU.

Each ``AdaLNZeroBlock`` is

    s, b, g <- Linear(t_emb).chunk(3)   (zero-init  =>  s = b = g = 0 at init)
    h       <- LayerNorm(x) * (1 + s) + b          (adaptive LayerNorm)
    a, c    <- Linear(h).chunk(2)
    h       <- act(a) * c                           (gated MLP)
    h       <- Dropout -> Linear(h)
    out     <- x + g * h                            (identity at init)

Zero-initialising the modulation (scale/shift/gate) and the final
projection is the AdaLN-zero recipe from DiT (Peebles & Xie 2023): the
network is exactly the identity flow at init. The inner MLP is a gated
linear unit (Shazeer 2020) whose gating activation is ``act``: SwiGLU for
``"silu"``, GeGLU for ``"gelu"``.

Public API
----------
* ``forward(y, t)``               -> velocity prediction, same shape as ``y``

Constructor kwargs (read from a config JSON or passed directly)
---------------------------------------------------------------
* ``input_dim``     int   data dimension                   (default DATA_DIM)
* ``hidden_dim``    int   block width                      (default HIDDEN_DIM)
* ``num_blocks``    int   number of residual blocks        (default 8)
* ``t_embed_dim``   int   sinusoidal embed dim, must be even (default 128)
* ``mlp_ratio``     int   inner width = mlp_ratio * hidden  (default 4)
* ``activation``    str   "silu" | "gelu" | "relu"          (default "silu")
                          used in the gated MLP and the time-embedding MLP
* ``dropout``       float in-block dropout                  (default 0.0)
* ``t_max_freq``    float highest Fourier frequency of the time embedding (default 1000.0)

Other keys in the config (e.g. ``ckpt``, ``flower``) are ignored here.
"""
import math
import torch
import torch.nn as nn


DATA_DIM = 234   # reduced Cartesian state: 2 * (118 - 1), slack bus removed
HIDDEN_DIM = 256


_ACTIVATIONS = {
    "silu": nn.SiLU,
    "gelu": nn.GELU,
    "relu": nn.ReLU,
}


class AdaLNZeroBlock(nn.Module):
    """Residual gated-MLP block with AdaLN-zero time conditioning.

    The time embedding produces three per-sample vectors: ``scale`` and
    ``shift`` modulate the (affine-free) LayerNorm output, and ``gate``
    scales the residual branch. All three come from a zero-initialised
    Linear, so ``forward(x, t_emb) == x`` exactly at init (AdaLN-zero,
    Peebles & Xie 2023). The inner MLP is a gated linear unit (Shazeer
    2020): two parallel projections ``a, c`` (fused in ``fc_in``), combined
    as ``act(a) * c`` with the configurable activation ``act``.

    Note: the *output* Linear is NOT
    zero-initialised -- zeroing both the gate and the output would kill
    the gradient of each (their grads are mutually proportional).
    """

    def __init__(self, dim, t_emb_dim, mlp_ratio=4, dropout=0.0, activation="silu"):
        super().__init__()
        try:
            act_cls = _ACTIVATIONS[activation.lower()]
        except KeyError:
            raise ValueError(
                f"Unknown activation {activation!r}. "
                f"Choose from {sorted(_ACTIVATIONS)}."
            )

        # LayerNorm without learnable affine: the affine is supplied by the
        # AdaLN (scale, shift) computed from t_emb.
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

        # AdaLN-zero conditioning: produces (scale, shift, gate) per sample.
        self.ada = nn.Linear(t_emb_dim, 3 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

        inner = int(mlp_ratio) * dim
        # Gated MLP: one projection for the activation branch, one for the
        # multiplicative branch, fused in a single Linear.
        self.fc_in = nn.Linear(dim, 2 * inner)
        self.act = act_cls()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc_out = nn.Linear(inner, dim)

    def forward(self, x, t_emb):
        scale, shift, gate = self.ada(t_emb).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        a, b = self.fc_in(h).chunk(2, dim=-1)
        h = self.act(a) * b
        h = self.drop(h)
        h = self.fc_out(h)
        return x + gate * h


class FlowMatching(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.in_features = int(kwargs.get("input_dim", DATA_DIM))
        self.hidden_dim  = int(kwargs.get("hidden_dim", HIDDEN_DIM))

        self.num_blocks = int(kwargs.get("num_blocks", 8))
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1. Got {self.num_blocks}.")

        self.t_embed_dim = int(kwargs.get("t_embed_dim", 128))
        if self.t_embed_dim % 2 != 0:
            raise ValueError(f"t_embed_dim must be even. Got {self.t_embed_dim}.")

        self.mlp_ratio  = int(kwargs.get("mlp_ratio", 4))
        self.activation = str(kwargs.get("activation", "silu"))
        self.dropout    = float(kwargs.get("dropout", 0.0))
        self.t_max_freq = float(kwargs.get("t_max_freq", 1000.0))

        # ---------- time embedding ----------
        half = self.t_embed_dim // 2
        # log-spaced frequencies: 1 .. t_max_freq.
        freqs = torch.exp(torch.linspace(0.0, math.log(self.t_max_freq), half))
        self.register_buffer("t_freqs", freqs)

        # 2-layer MLP that turns the Fourier features into a t_cond vector
        # of width ``hidden_dim``, which is what the residual blocks consume.
        self.t_proj = nn.Sequential(
            nn.Linear(self.t_embed_dim, self.hidden_dim),
            _ACTIVATIONS[self.activation.lower()](),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )

        # ---------- input / output projections ----------
        self.in_proj  = nn.Linear(self.in_features, self.hidden_dim)
        # Final layer follows DiT: time-modulated LayerNorm (zero-init
        # AdaLN, no gate needed here) followed by a zero-init projection,
        # so v_hat == 0 at initialisation (identity flow).
        self.out_norm = nn.LayerNorm(self.hidden_dim, elementwise_affine=False)
        self.out_ada = nn.Linear(self.hidden_dim, 2 * self.hidden_dim)
        nn.init.zeros_(self.out_ada.weight)
        nn.init.zeros_(self.out_ada.bias)
        self.out_proj = nn.Linear(self.hidden_dim, self.in_features)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # ---------- residual stack ----------
        self.blocks = nn.ModuleList([
            AdaLNZeroBlock(
                dim=self.hidden_dim,
                t_emb_dim=self.hidden_dim,
                mlp_ratio=self.mlp_ratio,
                dropout=self.dropout,
                activation=self.activation,
            )
            for _ in range(self.num_blocks)
        ])

    # --------------------------------------------------------------- helpers

    def _format_t(self, y, t):
        """Coerce the tensor ``t`` to shape (B, 1) on the same device/dtype
        as ``y``; ``t`` may have any rank with 1 or B elements."""
        t = t.to(device=y.device, dtype=y.dtype)

        # Flatten any rank into a 1-D vector, then broadcast/expand to (B,)
        # and reshape to (B, 1).
        t = t.reshape(-1)
        if t.numel() == 1:
            t = t.expand(y.shape[0])
        elif t.numel() != y.shape[0]:
            raise ValueError(
                f"t has {t.numel()} elements, expected 1 or {y.shape[0]} "
                f"(=y.shape[0])."
            )
        return t.reshape(-1, 1)  # (B, 1)

    def _embed_t(self, t):
        """Sinusoidal Fourier embedding -> 2-layer MLP -> (B, hidden_dim)."""
        angles = t * self.t_freqs.view(1, -1) * (2.0 * math.pi)        # (B, half)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (B, t_embed_dim)
        return self.t_proj(emb)                                         # (B, hidden_dim)

    # ----------------------------------------------------------- public API

    def forward(self, y, t):
        """Velocity prediction v_theta(y, t).

        Parameters
        ----------
        y : Tensor of shape (B, ...), where the trailing dims flatten to
            ``in_features``. Typical shapes: (B, in_features) or
            (B, 2, F) with 2*F == in_features.
        t : tensor of any rank with 1 or B elements (see ``_format_t``).

        Returns
        -------
        Tensor with the same shape as ``y``.
        """
        B = y.shape[0]
        y_flat = y.reshape(B, -1)

        t_flat = self._format_t(y_flat, t)         # (B, 1)
        t_cond = self._embed_t(t_flat)             # (B, hidden_dim)

        h = self.in_proj(y_flat)
        for block in self.blocks:
            h = block(h, t_cond)
        scale, shift = self.out_ada(t_cond).chunk(2, dim=-1)
        h = self.out_norm(h) * (1.0 + scale) + shift
        return self.out_proj(h).reshape_as(y)
