"""
memory_cores.py — memory networks with a shared outer model (indoor Paper-1 design).

Every memory network is   observation -> FRONT END -> MEMORY CORE -> (projection to 128) -> heads
  * front end   Linear(obs -> 128) + ELU, identical for every network (the MLP arm gets the same layer as the
                first layer of its heads, see rsl_rl_grid_cfg.py), so only the core differs;
  * core        the published equations of each family (references below), one block each (xLSTM: one mLSTM
                block + one sLSTM block), sized so every core has about the same number of trainable weights
                as a 128-unit LSTM (equal-parameter rule P; sizes in rsl_rl_grid_cfg.py);
  * projection  Linear(core width -> 128) when the core width is not 128, counted in the core's budget.
Actor and critic each own a separate memory (front end included).

References followed (official code read for Mamba and xLSTM):
  LSTM / GRU  torch.nn.LSTM / torch.nn.GRU.
  GTrXL       Parisotto et al., ICML 2020: TrXL-I layer with GRU-type gates (b_g = 2), LayerNorm before attention
              and MLP, ReLU on each sub-layer output before its gate, Transformer-XL relative attention
              (sinusoidal R, learned u / v biases), memory = the last M inputs of each layer (no gradient).
  Mamba       Gu & Dao 2023, state-spaces/mamba mamba_ssm/modules/mamba_simple.py (Mamba-1): in_proj -> causal
              depthwise conv -> SiLU -> x_proj (dt_rank = ceil(d/16), B, C) -> dt_proj + softplus ->
              h = exp(dt A) h + dt B x, y = C h + D x, y * SiLU(z) -> out_proj; dt bias / A (S4D-real) / D init as
              in the reference; block = x + Mixer(RMSNorm(x)), final RMSNorm.
  xLSTM       Beck et al., NeurIPS 2024, NX-AI/xlstm: mLSTM block (pre-LN, up-projection x2, causal conv + SiLU,
              headwise q/k/v, matrix memory with exponential input gate and log-sigmoid forget gate, multi-head
              norm, learnable skip, SiLU output gate, down-projection) followed by an sLSTM block (pre-LN, causal
              conv + SiLU for i/f, headwise gates, block-diagonal recurrence, exponential gating with stabiliser,
              multi-head norm, then pre-LN gated GeLU feed-forward x1.3); post-blocks LayerNorm. Initialisations
              as in the reference (small_init / wang_init, forget-gate bias schedules, zero recurrent weights).
Simplifications (documented): one block per family; GTrXL feed-forward width 4x; dropout off.

All packed memories use one causal `forward_sequence` for rollout (T = 1) and update (T = segment), so the
replayed policy equals the acting policy (scripts/uav_research/check_replay_kl.py).
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from hybrid_memory import PackedStateMemory
from rsl_rl.networks import Memory

FRONT_DIM = 128  # front-end width = width handed to the heads
# mLSTM lower bound exp(-m): exponent capped at the float32 limit. With m < -88.7, exp(-m) = inf gave
# h = num / inf = 0 forward but inf * 0 = NaN backward (xLSTM plain-PPO crashes). Identical for -m <= 88; above, h stays
# ~0 and the gradient through the bound is 0 instead of NaN.
_EXP_MAX = 88.0


class FrontEnd(nn.Sequential):
    def __init__(self, input_size: int, dim: int = FRONT_DIM):
        super().__init__(nn.Linear(input_size, dim), nn.ELU())


def _to(dim_in: int, dim_out: int) -> nn.Module:
    return nn.Identity() if dim_in == dim_out else nn.Linear(dim_in, dim_out)


# ═══════════════════════════════════════════════════════════════════
# LSTM / GRU (rsl_rl Memory: plain-tensor state, rsl_rl storage)
# ═══════════════════════════════════════════════════════════════════


class FrontEndRNNMemory(Memory):
    def __init__(self, input_size: int, rnn_type: str, hidden_size: int, out_dim: int = FRONT_DIM):
        super().__init__(FRONT_DIM, type=rnn_type, num_layers=1, hidden_size=hidden_size)
        self.front = FrontEnd(input_size)
        self.proj = _to(hidden_size, out_dim)

    def forward(self, input, masks=None, hidden_states=None):
        return self.proj(super().forward(self.front(input), masks, hidden_states))


# ═══════════════════════════════════════════════════════════════════
# GTrXL (Parisotto et al., ICML 2020)
# ═══════════════════════════════════════════════════════════════════


class _GRUGate(nn.Module):
    """g(x, y): r = s(W_r y + U_r x), z = s(W_z y + U_z x - b_g), h = tanh(W_g y + U_g (r * x)), (1-z) x + z h."""

    def __init__(self, dim: int, bg: float = 2.0):
        super().__init__()
        self.Wr, self.Ur = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.Wz, self.Uz = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.Wg, self.Ug = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.bg = nn.Parameter(torch.full((dim,), bg))

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        r = torch.sigmoid(self.Wr(y) + self.Ur(x))
        z = torch.sigmoid(self.Wz(y) + self.Uz(x) - self.bg)
        h = torch.tanh(self.Wg(y) + self.Ug(r * x))
        return (1.0 - z) * x + z * h


class _RelMultiHeadAttn(nn.Module):
    """Transformer-XL relative attention: score = (q + u)·k + (q + v)·W_R R_{i-j}, window of M past steps."""

    def __init__(self, dim: int, num_heads: int, memory_len: int):
        super().__init__()
        self.h, self.dh, self.M = num_heads, dim // num_heads, memory_len
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.r_net = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.u = nn.Parameter(torch.zeros(num_heads, self.dh))
        self.v = nn.Parameter(torch.zeros(num_heads, self.dh))
        inv_freq = 1.0 / (10000 ** (torch.arange(0.0, dim, 2.0) / dim))
        pos = torch.arange(memory_len + 1, dtype=torch.float)  # offset i - j = 0 .. M
        sinus = pos[:, None] * inv_freq[None]
        self.register_buffer("R", torch.cat([sinus.sin(), sinus.cos()], -1), persistent=False)  # [M+1, dim]

    def forward(self, x: Tensor, kv: Tensor) -> Tensor:
        """x [B,T,D] (normed queries), kv [B,M+T,D] (normed memory + inputs)."""
        B, T, D = x.shape
        S = kv.shape[1]
        q = self.qkv(x)[..., :D].view(B, T, self.h, self.dh)
        k, v = self.qkv(kv)[..., D:].split(D, -1)
        k, v = k.view(B, S, self.h, self.dh), v.view(B, S, self.h, self.dh)
        r = self.r_net(self.R).view(-1, self.h, self.dh)  # [M+1, h, dh]
        ac = torch.einsum("bthd,bshd->bhts", q + self.u, k)
        bd_all = torch.einsum("bthd,ohd->bhto", q + self.v, r)  # [B,h,T,M+1] by offset
        t = torch.arange(T, device=x.device)[:, None]
        s = torch.arange(S, device=x.device)[None]
        offset = (S - T) + t - s  # query t sits at kv index S-T+t
        allowed = (offset >= 0) & (offset <= self.M)
        bd = torch.gather(bd_all, 3, offset.clamp(0, self.M).expand(B, self.h, T, S))
        score = (ac + bd) / math.sqrt(self.dh)
        score = score.masked_fill(~allowed, float("-inf"))
        out = torch.einsum("bhts,bshd->bthd", score.softmax(-1), v).reshape(B, T, D)
        return self.o(out)


class _GTrXLLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, memory_len: int, ff_mult: int = 4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = _RelMultiHeadAttn(dim, num_heads, memory_len)
        self.mlp = nn.Sequential(nn.Linear(dim, ff_mult * dim), nn.ReLU(), nn.Linear(ff_mult * dim, dim))
        self.gate1, self.gate2 = _GRUGate(dim), _GRUGate(dim)

    def forward(self, x: Tensor, mem: Tensor) -> Tensor:
        kv = self.norm1(torch.cat([mem, x], dim=1))
        y = self.gate1(x, F.relu(self.attn(kv[:, -x.shape[1]:], kv)))
        return self.gate2(y, F.relu(self.mlp(self.norm2(y))))


class GTrXLCore(PackedStateMemory):
    """state = (window,), window [1, B, M, D]: the last M inputs of the layer (stop-gradient)."""

    def __init__(self, input_size: int, dim: int, num_heads: int = 4, memory_len: int = 128, out_dim: int = FRONT_DIM):
        super().__init__()
        self.dim, self.memory_len = dim, memory_len
        self.front = FrontEnd(input_size)
        self.inp = _to(FRONT_DIM, dim)
        self.layer = _GTrXLLayer(dim, num_heads, memory_len)
        self.proj = _to(dim, out_dim)

    def init_state(self, batch_size, device):
        return (torch.zeros(1, batch_size, self.memory_len, self.dim, device=device),)

    def forward_sequence(self, x, state):
        (window,) = state
        h = self.inp(self.front(x))
        mem = window[0]
        new_window = torch.cat([mem, h], dim=1)[:, -self.memory_len:].detach()
        return self.proj(self.layer(h, mem.detach())), (new_window.unsqueeze(0),)


# ═══════════════════════════════════════════════════════════════════
# Mamba-1 (Gu & Dao 2023; state-spaces/mamba mamba_simple.py)
# ═══════════════════════════════════════════════════════════════════


class _MambaMixer(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 dt_min: float = 0.001, dt_max: float = 0.1, dt_init_floor: float = 1e-4):
        super().__init__()
        self.d_inner, self.d_state, self.d_conv = expand * d_model, d_state, d_conv
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        std = self.dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -std, std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        A = torch.arange(1, d_state + 1, dtype=torch.float).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))  # S4D-real
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x: Tensor, ssm: Tensor, conv: Tensor):
        """x [B,T,d_model], ssm [B,d_inner,d_state], conv [B,d_inner,d_conv-1]."""
        xs, z = self.in_proj(x).chunk(2, dim=-1)
        xc = torch.cat([conv, xs.transpose(1, 2)], dim=2)
        new_conv = xc[:, :, -(self.d_conv - 1):]
        xs = F.silu(F.conv1d(xc, self.conv1d.weight, self.conv1d.bias, groups=self.d_inner).transpose(1, 2))
        dt, Bp, Cp = self.x_proj(xs).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))  # [B,T,d_inner]
        A = -torch.exp(self.A_log)  # [d_inner, d_state]
        dA = torch.exp(dt.unsqueeze(-1) * A)  # [B,T,d_inner,d_state]
        dBx = (dt * xs).unsqueeze(-1) * Bp.unsqueeze(2)  # dt B x
        h, ys = ssm, []
        for dA_t, dBx_t, C_t in zip(dA.unbind(1), dBx.unbind(1), Cp.unbind(1)):
            h = dA_t * h + dBx_t
            ys.append((h * C_t.unsqueeze(1)).sum(-1))
        y = torch.stack(ys, dim=1) + self.D * xs
        return self.out_proj(y * F.silu(z)), h, new_conv


class MambaCore(PackedStateMemory):
    """state = (ssm [1,B,d_inner,d_state], conv [1,B,d_inner,d_conv-1])."""

    def __init__(self, input_size: int, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 out_dim: int = FRONT_DIM):
        super().__init__()
        self.front = FrontEnd(input_size)
        self.inp = _to(FRONT_DIM, d_model)
        self.norm = nn.RMSNorm(d_model)
        self.mixer = _MambaMixer(d_model, d_state, d_conv, expand)
        self.norm_f = nn.RMSNorm(d_model)
        self.proj = _to(d_model, out_dim)

    def init_state(self, batch_size, device):
        m = self.mixer
        return (torch.zeros(1, batch_size, m.d_inner, m.d_state, device=device),
                torch.zeros(1, batch_size, m.d_inner, m.d_conv - 1, device=device))

    def forward_sequence(self, x, state):
        ssm, conv = state
        x = self.inp(self.front(x))
        y, s, c = self.mixer(self.norm(x), ssm[0], conv[0])
        return self.proj(self.norm_f(x + y)), (s.unsqueeze(0), c.unsqueeze(0))


# ═══════════════════════════════════════════════════════════════════
# xLSTM (Beck et al., NeurIPS 2024; NX-AI/xlstm): one mLSTM block + one sLSTM block
# ═══════════════════════════════════════════════════════════════════


def _small_init_(w: Tensor, dim: int):
    nn.init.normal_(w, 0.0, math.sqrt(2 / (5 * dim)))


def _wang_init_(w: Tensor, dim: int, num_blocks: int):
    nn.init.normal_(w, 0.0, 2 / num_blocks / math.sqrt(dim))


def _round_up(x: float, multiple: int = 64) -> int:
    return int(math.ceil(x / multiple) * multiple)


class _LN(nn.Module):
    """xLSTM LayerNorm: weight = 1 + w (w initialised to 0), no bias."""

    def __init__(self, dim: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return F.layer_norm(x, (x.shape[-1],), 1.0 + self.w, None, 1e-5)


class _MultiHeadLN(_LN):
    """group norm over heads: x [..., NH*DH]."""

    def __init__(self, dim: int, num_heads: int):
        super().__init__(dim)
        self.nh = num_heads

    def forward(self, x):
        shp = x.shape
        y = F.group_norm(x.reshape(-1, shp[-1]), self.nh, 1.0 + self.w, None, 1e-5)
        return y.view(shp)


class _HeadwiseLinear(nn.Module):
    """block-diagonal linear (LinearHeadwiseExpand, no bias)."""

    def __init__(self, dim: int, num_heads: int, init_dim: int):
        super().__init__()
        self.nh = num_heads
        self.weight = nn.Parameter(torch.empty(num_heads, dim // num_heads, dim // num_heads))
        _small_init_(self.weight, init_dim)

    def forward(self, x):
        shp = x.shape
        y = torch.einsum("...hd,hod->...ho", x.view(*shp[:-1], self.nh, -1), self.weight)
        return y.reshape(shp)


class _CausalConv(nn.Module):
    """depthwise causal conv with carried state [B, F, k-1]."""

    def __init__(self, dim: int, k: int = 4):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(dim, dim, k, groups=dim, bias=True)

    def forward(self, x: Tensor, state: Tensor):
        xc = torch.cat([state, x.transpose(1, 2)], dim=2)
        return F.conv1d(xc, self.conv.weight, self.conv.bias, groups=xc.shape[1]).transpose(1, 2), xc[:, :, -(self.k - 1):]


class _mLSTMBlock(nn.Module):
    def __init__(self, d: int, num_heads: int = 4, proj_factor: float = 2.0, qkv_blocksize: int = 4, num_blocks: int = 2):
        super().__init__()
        self.E = _round_up(proj_factor * d)
        self.nh, self.dh = num_heads, self.E // num_heads
        self.norm = _LN(d)
        self.proj_up = nn.Linear(d, 2 * self.E, bias=False)
        self.conv = _CausalConv(self.E)
        self.q = _HeadwiseLinear(self.E, self.E // qkv_blocksize, d)
        self.k = _HeadwiseLinear(self.E, self.E // qkv_blocksize, d)
        self.v = _HeadwiseLinear(self.E, self.E // qkv_blocksize, d)
        self.igate = nn.Linear(3 * self.E, num_heads)
        self.fgate = nn.Linear(3 * self.E, num_heads)
        self.outnorm = _MultiHeadLN(self.E, num_heads)
        self.skip = nn.Parameter(torch.ones(self.E))
        self.proj_down = nn.Linear(self.E, d, bias=False)
        _small_init_(self.proj_up.weight, d)
        _wang_init_(self.proj_down.weight, d, num_blocks)
        nn.init.zeros_(self.fgate.weight)
        with torch.no_grad():
            self.fgate.bias.copy_(torch.linspace(3.0, 6.0, num_heads))
        nn.init.zeros_(self.igate.weight)
        nn.init.normal_(self.igate.bias, 0.0, 0.1)

    def forward(self, x: Tensor, C: Tensor, n: Tensor, m: Tensor, conv: Tensor):
        """x [B,T,d]; C [B,NH,DH,DH], n [B,NH,DH], m [B,NH], conv [B,E,3]."""
        B, T, _ = x.shape
        xm, z = self.proj_up(self.norm(x)).split(self.E, dim=-1)
        xc, conv = self.conv(xm, conv)
        xc = F.silu(xc)
        q, k, v = self.q(xc), self.k(xc), self.v(xm)
        gin = torch.cat([q, k, v], dim=-1)
        ig, fg = self.igate(gin), F.logsigmoid(self.fgate(gin))  # [B,T,NH]
        q, k, v = (t.view(B, T, self.nh, self.dh) for t in (q, k, v))
        k = k / math.sqrt(self.dh)
        if T == 1:  # recurrent step (recurrent_step_stabilized_simple)
            m_new = torch.maximum(fg[:, 0] + m, ig[:, 0])
            f_act = torch.exp(fg[:, 0] + m - m_new)[..., None]
            i_act = torch.exp(ig[:, 0] - m_new)[..., None]
            C = f_act[..., None] * C + i_act[..., None] * (k[:, 0, :, :, None] * v[:, 0, :, None, :])
            n = f_act * n + i_act * k[:, 0]
            num = torch.einsum("bhd,bhde->bhe", q[:, 0], C)
            den = torch.maximum((q[:, 0] * n).sum(-1).abs(), torch.exp((-m_new).clamp(max=_EXP_MAX)))[..., None] + 1e-6
            h, m = (num / den).unsqueeze(1), m_new
        else:  # the same recurrence in parallel form, starting from the carried state (C, n, m)
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B,NH,T,DH]
            ig, fc = ig.transpose(1, 2), torch.cumsum(fg.transpose(1, 2), dim=-1)  # [B,NH,T]
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            logw = (fc[..., :, None] - fc[..., None, :] + ig[..., None, :]).masked_fill(~causal, float("-inf"))
            log0 = fc + m[..., None]  # weight of the carried state
            m_t = torch.maximum(logw.amax(-1), log0)  # [B,NH,T] = the recurrent stabiliser
            w = torch.exp(logw - m_t[..., None])
            w0 = torch.exp(log0 - m_t)
            qk = (q @ k.transpose(-1, -2)) * w  # [B,NH,T,T]
            num = qk @ v + w0[..., None] * (q @ C)
            den = torch.maximum((qk.sum(-1) + w0 * (q * n[:, :, None]).sum(-1)).abs(),
                                torch.exp((-m_t).clamp(max=_EXP_MAX))) + 1e-6
            h = (num / den[..., None]).transpose(1, 2)  # [B,T,NH,DH]
            wl, w0l = w[..., -1, :], w0[..., -1]  # state after the last step
            C = w0l[..., None, None] * C + torch.einsum("bhs,bhsd,bhse->bhde", wl, k, v)
            n = w0l[..., None] * n + torch.einsum("bhs,bhsd->bhd", wl, k)
            m = m_t[..., -1]
        h = self.outnorm(h.reshape(B, T, self.E))
        h = (h + self.skip * xc) * F.silu(z)
        return x + self.proj_down(h), C, n, m, conv


def _slstm_scan_eager(Wxb: Tensor, R: Tensor, y: Tensor, c: Tensor, n: Tensor, m: Tensor):
    """sLSTM recurrence (vanilla slstm_forward_pointwise). Wxb [B,T,4,d] = input part + bias, R [NH,DH,4,DH]."""
    B, T = Wxb.shape[0], Wxb.shape[1]
    nh, dh = R.shape[0], R.shape[1]
    ys = []
    for t in range(T):
        Ry = torch.einsum("bhi,higo->bgho", y.view(B, nh, dh), R).reshape(B, 4, nh * dh)
        raw = Wxb[:, t] + Ry
        ir, fr, zr, orw = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
        logf_m = m + F.logsigmoid(fr)
        m_new = torch.where(n == 0.0, ir, torch.maximum(ir, logf_m))
        i_g = torch.clamp(torch.exp(ir - m_new), max=1.0)
        f_g = torch.clamp(torch.exp(logf_m - m_new), max=1.0)
        c = f_g * c + i_g * torch.tanh(zr)
        n = f_g * n + i_g
        y = torch.sigmoid(orw) * c / n
        m = m_new
        ys.append(y)
    return torch.stack(ys, dim=1), y, c, n, m


# Fast path: the same recurrence with a hand-written backward (no torch.compile: its compile workers caused a
# global host-RAM OOM). The stabiliser m only rescales c and n together, so y = o c / n does not
# depend on it and its gradient is exactly zero; the backward therefore treats m as a constant. Checked against
# finite differences and against autograd through _slstm_scan_eager (scripts in the session notes).


@torch.jit.script
def _slstm_fwd(Wxb: Tensor, R: Tensor, y: Tensor, c: Tensor, n: Tensor, m: Tensor):
    B, T = Wxb.shape[0], Wxb.shape[1]
    nh, dh = R.shape[0], R.shape[1]
    Yp, Cp, Np, U, V, TZ, O, C, N, SF = [], [], [], [], [], [], [], [], [], []
    for t in range(T):
        Ry = torch.einsum("bhi,higo->bgho", y.view(B, nh, dh), R).reshape(B, 4, nh * dh)
        raw = Wxb[:, t] + Ry
        ir, fr, zr, orw = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
        logf_m = m + F.logsigmoid(fr)
        m_new = torch.where(n == 0.0, ir, torch.maximum(ir, logf_m))
        u = torch.clamp(torch.exp(ir - m_new), max=1.0)
        v = torch.clamp(torch.exp(logf_m - m_new), max=1.0)
        tz = torch.tanh(zr)
        o = torch.sigmoid(orw)
        Yp.append(y)
        Cp.append(c)
        Np.append(n)
        c = v * c + u * tz
        n = v * n + u
        y = o * c / n
        m = m_new
        U.append(u)
        V.append(v)
        TZ.append(tz)
        O.append(o)
        C.append(c)
        N.append(n)
        SF.append(torch.sigmoid(-fr))
    saved = [torch.stack(a, 0) for a in (Yp, Cp, Np, U, V, TZ, O, C, N, SF)]
    return saved, y, c, n, m


@torch.jit.script
def _slstm_bwd(gH: Tensor, R: Tensor, Yp: Tensor, Cp: Tensor, Np: Tensor, U: Tensor, V: Tensor, TZ: Tensor,
               O: Tensor, C: Tensor, N: Tensor, SF: Tensor):
    T, B, d = U.shape[0], U.shape[1], U.shape[2]
    nh, dh = R.shape[0], R.shape[1]
    gWxb = torch.zeros(B, T, 4, d, dtype=U.dtype, device=U.device)
    gR = torch.zeros_like(R)
    gy_c = torch.zeros(B, d, dtype=U.dtype, device=U.device)
    gc_c = torch.zeros_like(gy_c)
    gn_c = torch.zeros_like(gy_c)
    for t in range(T - 1, -1, -1):
        gy = gH[:, t] + gy_c
        o, c, n = O[t], C[t], N[t]
        gor = gy * c / n * o * (1.0 - o)
        gc = gy * o / n + gc_c
        gn = -gy * o * c / (n * n) + gn_c
        gv = gc * Cp[t] + gn * Np[t]
        gu = gc * TZ[t] + gn
        gzr = gc * U[t] * (1.0 - TZ[t] * TZ[t])
        gir = gu * U[t]
        gfr = gv * V[t] * SF[t]
        graw = torch.stack([gir, gfr, gzr, gor], dim=1)  # [B,4,d]
        gWxb[:, t] = graw
        g4 = graw.view(B, 4, nh, dh)
        gR += torch.einsum("bhi,bgho->higo", Yp[t].view(B, nh, dh), g4)
        gy_c = torch.einsum("bgho,higo->bhi", g4, R).reshape(B, d)
        gc_c = gc * V[t]
        gn_c = gn * V[t]
    return gWxb, gR


class _SLSTMScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Wxb, R, y, c, n, m):
        saved, y, c, n, m = _slstm_fwd(Wxb, R, y, c, n, m)
        ctx.save_for_backward(R, *saved)
        Yp = saved[0]
        hs = torch.cat([Yp[1:], y.unsqueeze(0)], 0).transpose(0, 1).contiguous()  # outputs y_1..y_T [B,T,d]
        ctx.mark_non_differentiable(y, c, n, m)
        return hs, y, c, n, m

    @staticmethod
    def backward(ctx, gH, gy, gc, gn, gm):
        R, *saved = ctx.saved_tensors
        gWxb, gR = _slstm_bwd(gH.contiguous(), R, *saved)
        return gWxb, gR, None, None, None, None


def _slstm_scan(Wxb: Tensor, R: Tensor, y: Tensor, c: Tensor, n: Tensor, m: Tensor):
    if os.environ.get("UAV_SLSTM_AUTOGRAD", "0") == "1":  # reference path (autograd through the loop)
        return _slstm_scan_script(Wxb, R, y, c, n, m)
    return _SLSTMScan.apply(Wxb, R, y, c, n, m)


_slstm_scan_script = torch.jit.script(_slstm_scan_eager)


class _sLSTMBlock(nn.Module):
    def __init__(self, d: int, num_heads: int = 4, ff_factor: float = 1.3, block_idx: int = 1, num_blocks: int = 2):
        super().__init__()
        self.d, self.nh, self.dh = d, num_heads, d // num_heads
        self.norm = _LN(d)
        self.conv = _CausalConv(d)
        self.Wi, self.Wf = _HeadwiseLinear(d, num_heads, d), _HeadwiseLinear(d, num_heads, d)
        self.Wz, self.Wo = _HeadwiseLinear(d, num_heads, d), _HeadwiseLinear(d, num_heads, d)
        self.R = nn.Parameter(torch.zeros(num_heads, self.dh, 4, self.dh))  # recurrent_weight_init = zeros
        bias = torch.zeros(4, num_heads, self.dh)
        ratio = block_idx / (num_blocks - 1) if num_blocks > 1 else 0.0
        bias[1] = -(-5.0 + 12.0 * (torch.arange(self.dh) / (self.dh - 1)) ** (0.3 + 1.3 * ratio))  # forget gate
        self.b = nn.Parameter(bias)
        self.group_norm = _MultiHeadLN(d, num_heads)
        self.ffn_norm = _LN(d)
        self.up_dim = _round_up(ff_factor * d)
        self.ffn_up = nn.Linear(d, 2 * self.up_dim, bias=False)
        self.ffn_down = nn.Linear(self.up_dim, d, bias=False)
        _small_init_(self.ffn_up.weight, d)
        _wang_init_(self.ffn_down.weight, d, num_blocks)

    def forward(self, x: Tensor, y: Tensor, c: Tensor, n: Tensor, m: Tensor, conv: Tensor):
        """x [B,T,d]; y, c, n, m [B,d]; conv [B,d,3]."""
        B, T, _ = x.shape
        xn = self.norm(x)
        xc, conv = self.conv(xn, conv)
        xc = F.silu(xc)
        Wx = torch.stack([self.Wi(xc), self.Wf(xc), self.Wz(xn), self.Wo(xn)], dim=2)  # [B,T,4,d]
        hs, y, c, n, m = _slstm_scan(Wx + self.b.reshape(4, self.d), self.R, y, c, n, m)
        x = x + self.group_norm(hs)
        g, u = self.ffn_up(self.ffn_norm(x)).split(self.up_dim, dim=-1)
        return x + self.ffn_down(F.gelu(g) * u), y, c, n, m, conv


class xLSTMCore(PackedStateMemory):
    """xLSTM[1:1]: mLSTM block then sLSTM block, post-blocks LayerNorm.
    state = (C [1,B,NH,DH,DH], n [1,B,NH,DH], m [1,B,NH], conv_m [1,B,E,3],
             y, c, n_s, m_s [1,B,d], conv_s [1,B,d,3])."""

    def __init__(self, input_size: int, d: int, num_heads: int = 4, out_dim: int = FRONT_DIM):
        super().__init__()
        self.d = d
        self.front = FrontEnd(input_size)
        self.inp = _to(FRONT_DIM, d)
        self.mblock = _mLSTMBlock(d, num_heads)
        self.sblock = _sLSTMBlock(d, num_heads)
        self.post_norm = _LN(d)
        self.proj = _to(d, out_dim)

    def init_state(self, batch_size, device):
        mb, z = self.mblock, lambda *s: torch.zeros(1, batch_size, *s, device=device)
        return (z(mb.nh, mb.dh, mb.dh), z(mb.nh, mb.dh), z(mb.nh), z(mb.E, 3),
                z(self.d), z(self.d), z(self.d), z(self.d), z(self.d, 3))

    def forward_sequence(self, x, state):
        C, n, m, cm, y, c, ns, ms, cs = (s[0] for s in state)
        x = self.inp(self.front(x))
        x, C, n, m, cm = self.mblock(x, C, n, m, cm)
        x, y, c, ns, ms, cs = self.sblock(x, y, c, ns, ms, cs)
        return self.proj(self.post_norm(x)), tuple(s.unsqueeze(0) for s in (C, n, m, cm, y, c, ns, ms, cs))
