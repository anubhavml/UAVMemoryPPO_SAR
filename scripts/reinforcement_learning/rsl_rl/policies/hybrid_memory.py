"""
hybrid_memory.py — GTrXL / Mamba / xLSTM memories for rsl_rl 3.0.1 ActorCriticRecurrent.

WHY THIS WAS REWRITTEN (verified against rsl_rl 3.0.1 source)
──────────────────────────────────────────────────────────────────────
The previous version computed different functions at rollout time and at PPO-update time:
  * update (batch) mode restarted every trajectory segment from a ZERO state, although at
    rollout time segments that began in an earlier rollout had carried context. With 750-step
    episodes and 48-step rollouts almost every segment is such a continuation.
  * GTrXL batch mode attended over the whole padded segment with no causal mask, i.e. each
    step saw its own future (and padding) during the update but not during the rollout.
  * With the `mamba-ssm` / `xlstm` packages installed the rollout path passed no state at all,
    so those policies were memoryless while acting.
The mismatch makes old log-probs/values inconsistent with the ones recomputed in the update,
so PPO's ratio is wrong from the first epoch. Results from those arms are not interpretable.

DESIGN NOW
──────────
Every memory is a `PackedStateMemory`:
  state      = tuple of tensors, environment dimension at index 1
  forward_sequence(x[B,T,D], state) -> (out[B,T,H], new_state)   -- one causal function
Rollout calls it with T=1 and the carried state; the update calls it on each padded segment
with the state stored at the segment start (PackedStateRolloutStorage). Same function, same
state -> identical outputs. Official CUDA packages are not used because their public modules
do not accept an initial state; everything is pure PyTorch.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rsl_rl.utils import unpad_trajectories


class PackedStateMemory(nn.Module):
    """Base class. Subclasses implement `init_state` and `forward_sequence`."""

    def __init__(self):
        super().__init__()
        self.hidden_states: tuple[Tensor, ...] | None = None

    def init_state(self, batch_size: int, device: torch.device) -> tuple[Tensor, ...]:
        raise NotImplementedError

    def forward_sequence(self, x: Tensor, state: tuple[Tensor, ...]) -> tuple[Tensor, tuple[Tensor, ...]]:
        raise NotImplementedError

    def forward(self, input: Tensor, masks: Tensor | None = None, hidden_states=None) -> Tensor:
        if masks is not None:
            # PPO update: input [T, B_traj, D], hidden_states = state at each segment start
            batch = input.shape[1]
            if hidden_states is None:
                hidden_states = self.init_state(batch, input.device)
            out, _ = self.forward_sequence(input.transpose(0, 1), hidden_states)
            return unpad_trajectories(out.transpose(0, 1), masks)
        # rollout / inference: input [B, D]
        batch = input.shape[0]
        if self.hidden_states is None or self.hidden_states[0].shape[1] != batch:
            self.hidden_states = self.init_state(batch, input.device)
        out, self.hidden_states = self.forward_sequence(input.unsqueeze(1), self.hidden_states)
        return out.transpose(0, 1)  # [1, B, H]

    def reset(self, dones=None, hidden_states=None):
        if dones is None:
            self.hidden_states = hidden_states
            return
        if self.hidden_states is None:
            return
        done_mask = dones.view(-1) == 1
        for s in self.hidden_states:
            s[:, done_mask] = 0.0

    def detach_hidden_states(self, dones=None):
        if self.hidden_states is not None:
            self.hidden_states = tuple(s.detach() for s in self.hidden_states)


# ═══════════════════════════════════════════════════════════════════
# 1. GTrXL — Parisotto et al., ICML 2020, arXiv:1910.06764
#    Memory = the last M inputs of each layer (Transformer-XL style). Each step attends to its
#    M predecessors plus itself, with a learned relative-position bias.
# ═══════════════════════════════════════════════════════════════════


class _GRUGate(nn.Module):
    """GRU-type gate; bias 2.0 keeps it close to identity at init."""

    def __init__(self, dim: int):
        super().__init__()
        self.Wr = nn.Linear(dim, dim, bias=False)
        self.Ur = nn.Linear(dim, dim, bias=False)
        self.Wz = nn.Linear(dim, dim, bias=False)
        self.Uz = nn.Linear(dim, dim, bias=False)
        self.Wg = nn.Linear(dim, dim, bias=False)
        self.Ug = nn.Linear(dim, dim, bias=False)
        self.bg = nn.Parameter(torch.full((dim,), 2.0))

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        r = torch.sigmoid(self.Wr(y) + self.Ur(x))
        z = torch.sigmoid(self.Wz(y) + self.Uz(x) - self.bg)
        h = torch.tanh(self.Wg(y) + self.Ug(r * x))
        return (1.0 - z) * x + z * h


class _GTrXLLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.ReLU(), nn.Linear(dim * 2, dim))
        self.gate1 = _GRUGate(dim)
        self.gate2 = _GRUGate(dim)

    def forward(self, x: Tensor, mem: Tensor, attn_bias: Tensor) -> Tensor:
        """x [B,T,D], mem [B,M,D], attn_bias [T, M+T] (additive, -inf = blocked)."""
        kv = self.norm1(torch.cat([mem, x], dim=1))
        a, _ = self.attn(self.norm1(x), kv, kv, attn_mask=attn_bias, need_weights=False)
        x = self.gate1(x, a)
        return self.gate2(x, self.mlp(self.norm2(x)))


class GTrXLMemory(PackedStateMemory):
    """state = (window,) with window [num_layers, B, memory_len, hidden]."""

    def __init__(self, input_size: int, hidden_size: int = 128, num_layers: int = 1, num_heads: int = 4,
                 memory_len: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.memory_len = memory_len
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.layers = nn.ModuleList([_GTrXLLayer(hidden_size, num_heads) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)
        # relative position bias, offset 0 (self) .. memory_len (oldest)
        self.rel_bias = nn.Parameter(torch.zeros(memory_len + 1))

    def init_state(self, batch_size, device):
        return (torch.zeros(self.num_layers, batch_size, self.memory_len, self.hidden_size, device=device),)

    def _attn_bias(self, T: int, device) -> Tensor:
        M = self.memory_len
        t = torch.arange(T, device=device).unsqueeze(1)
        j = torch.arange(M + T, device=device).unsqueeze(0)
        offset = M + t - j  # query t sits at kv index M+t
        allowed = (offset >= 0) & (offset <= M)
        bias = self.rel_bias[offset.clamp(0, M)]
        return bias.masked_fill(~allowed, float("-inf"))

    def forward_sequence(self, x, state):
        (window,) = state
        h = self.input_proj(x)
        bias = self._attn_bias(h.shape[1], h.device)
        new_window = []
        for i, layer in enumerate(self.layers):
            mem = window[i]
            new_window.append(torch.cat([mem, h], dim=1)[:, -self.memory_len:])
            h = layer(h, mem, bias)
        return self.norm(h), (torch.stack(new_window, dim=0),)


# ═══════════════════════════════════════════════════════════════════
# 2. Mamba (selective SSM) — Gu & Dao 2023, arXiv:2312.00752
#    Simplified block (scalar dt per step). Causal depthwise conv now carries its state.
# ═══════════════════════════════════════════════════════════════════


class _MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_inner = d_model * expand
        self.d_state = d_state
        self.d_conv = d_conv
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner, bias=True)
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + 1, bias=False)
        self.dt_proj = nn.Linear(1, self.d_inner, bias=True)
        A = torch.arange(1, d_state + 1, dtype=torch.float).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def scan(self, x: Tensor, ssm: Tensor, conv: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """x [B,T,d_model], ssm [B,d_inner,d_state], conv [B,d_inner,d_conv-1]."""
        x1, z = self.in_proj(x).chunk(2, dim=-1)
        xc = torch.cat([conv, x1.transpose(1, 2)], dim=2)  # [B, d_inner, d_conv-1+T]
        new_conv = xc[:, :, -(self.d_conv - 1):]
        x1 = F.silu(F.conv1d(xc, self.conv1d.weight, self.conv1d.bias, groups=self.d_inner).transpose(1, 2))
        p = self.x_proj(x1)
        Bp, Cp = p[..., : self.d_state], p[..., self.d_state : 2 * self.d_state]
        dt = F.softplus(self.dt_proj(p[..., -1:]))  # [B,T,d_inner]
        A = -torch.exp(self.A_log)
        dA = torch.exp(dt.unsqueeze(-1) * A)  # [B,T,d_inner,d_state]
        dBx = x1.unsqueeze(-1) * Bp.unsqueeze(2)
        h = ssm
        ys = []
        # unbind once: indexing [:, t] inside the loop makes autograd materialise a full-size gradient per step
        for dA_t, dBx_t, C_t in zip(dA.unbind(1), dBx.unbind(1), Cp.unbind(1)):
            h = dA_t * h + dBx_t
            ys.append((h * C_t.unsqueeze(1)).sum(-1))
        y = torch.stack(ys, dim=1) + self.D * x1
        return self.out_proj(y * F.silu(z)), h, new_conv


class MambaMemory(PackedStateMemory):
    """state = (ssm [L,B,d_inner,d_state], conv [L,B,d_inner,d_conv-1])."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.d_inner = hidden_size * expand
        self.d_state = d_state
        self.d_conv = d_conv
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.blocks = nn.ModuleList([_MambaBlock(hidden_size, d_state, d_conv, expand) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)

    def init_state(self, batch_size, device):
        return (
            torch.zeros(self.num_layers, batch_size, self.d_inner, self.d_state, device=device),
            torch.zeros(self.num_layers, batch_size, self.d_inner, self.d_conv - 1, device=device),
        )

    def forward_sequence(self, x, state):
        ssm, conv = state
        x = self.input_proj(x)
        new_ssm, new_conv = [], []
        for i, blk in enumerate(self.blocks):
            y, s, c = blk.scan(x, ssm[i], conv[i])
            x = x + y
            new_ssm.append(s)
            new_conv.append(c)
        return self.norm(x), (torch.stack(new_ssm, 0), torch.stack(new_conv, 0))


# ═══════════════════════════════════════════════════════════════════
# 3. xLSTM (sLSTM cells) — Beck et al. 2024, arXiv:2405.04517
# ═══════════════════════════════════════════════════════════════════


class _sLSTMCell(nn.Module):
    """sLSTM with exponential input/forget gates and a log-space stabiliser m."""

    def __init__(self, input_size: int, H: int):
        super().__init__()
        self.H = H
        self.W = nn.Linear(input_size, 3 * H, bias=True)
        self.R = nn.Linear(H, 3 * H, bias=False)
        self.Wo = nn.Linear(input_size, H, bias=True)
        self.Ro = nn.Linear(H, H, bias=False)

    def step(self, x: Tensor, h: Tensor, c: Tensor, n: Tensor, m: Tensor):
        z, it, ft = (self.W(x) + self.R(h)).chunk(3, dim=-1)
        z = torch.tanh(z)
        m_new = torch.max(ft + m, it)
        ig = torch.exp(it - m_new)
        fg = torch.exp(ft + m - m_new)
        c_new = fg * c + ig * z
        n_new = fg * n + ig
        h_tld = c_new / torch.clamp(n_new.abs(), min=1.0)
        h_new = torch.sigmoid(self.Wo(x) + self.Ro(h)) * torch.tanh(h_tld)
        return h_new, c_new, n_new, m_new


class xLSTMMemory(PackedStateMemory):
    """state = (h, c, n, m), each [num_layers, B, hidden]."""

    def __init__(self, input_size: int, hidden_size: int = 128, num_layers: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.cells = nn.ModuleList([_sLSTMCell(hidden_size, hidden_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)

    def init_state(self, batch_size, device):
        return tuple(torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device) for _ in range(4))

    def forward_sequence(self, x, state):
        h, c, n, m = state
        x = self.input_proj(x)
        new = [[], [], [], []]
        for i, cell in enumerate(self.cells):
            s = (h[i], c[i], n[i], m[i])
            outs = []
            for x_t in x.unbind(1):
                s = cell.step(x_t, *s)
                outs.append(s[0])
            x = torch.stack(outs, dim=1)
            for k in range(4):
                new[k].append(s[k])
        return self.norm(x), tuple(torch.stack(v, 0) for v in new)
