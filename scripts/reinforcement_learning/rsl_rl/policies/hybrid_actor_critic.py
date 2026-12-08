"""
hybrid_actor_critic.py — GTrXL / Mamba / xLSTM (and POPGym-style GRU) actor-critics for rsl_rl 3.0.1.

Subclasses ActorCriticRecurrent and replaces memory_a / memory_c only. act(), evaluate(),
reset(), distributions, normalisation and MLP heads are inherited unchanged, so the L2 factor
differs from the LSTM arm only in the memory module.

`packed_recurrent_state = True` tells ModularPPO to use PackedStateRolloutStorage, which stores
the (non-LSTM-shaped) state at rollout start and hands it back per trajectory segment.

The policy classes are resolved by name by ModularOnPolicyRunner (see runners/modular_runner.py).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_memory import GTrXLMemory, MambaMemory, xLSTMMemory  # noqa: E402

import torch.nn as nn  # noqa: E402

from rsl_rl.modules import ActorCriticRecurrent  # noqa: E402
from rsl_rl.networks import Memory  # noqa: E402


def _obs_dims(obs, obs_groups):
    actor = sum(obs[g].shape[-1] for g in obs_groups["policy"])
    critic = sum(obs[g].shape[-1] for g in obs_groups["critic"])
    return actor, critic


class _PackedStateActorCritic(ActorCriticRecurrent):
    packed_recurrent_state = True

    def __init__(self, obs, obs_groups, num_actions, memory_out_dim: int, **kwargs):
        kwargs["rnn_hidden_dim"] = memory_out_dim  # sets the MLP-head input size
        kwargs["rnn_type"] = "lstm"  # placeholder, replaced below
        kwargs.setdefault("rnn_num_layers", 1)
        super().__init__(obs, obs_groups, num_actions, **kwargs)


class GTrXLActorCritic(_PackedStateActorCritic):
    """Gated Transformer-XL memory (causal sliding window of `gtrxl_memory_len` past steps)."""

    def __init__(self, obs, obs_groups, num_actions, gtrxl_hidden_dim: int = 128, gtrxl_num_layers: int = 1,
                 gtrxl_num_heads: int = 4, gtrxl_memory_len: int = 32, **kwargs):
        super().__init__(obs, obs_groups, num_actions, gtrxl_hidden_dim, **kwargs)
        na, nc = _obs_dims(obs, obs_groups)
        self.memory_a = GTrXLMemory(na, gtrxl_hidden_dim, gtrxl_num_layers, gtrxl_num_heads, gtrxl_memory_len)
        self.memory_c = GTrXLMemory(nc, gtrxl_hidden_dim, gtrxl_num_layers, gtrxl_num_heads, gtrxl_memory_len)
        print(f"[GTrXLActorCritic] dim={gtrxl_hidden_dim} layers={gtrxl_num_layers} "
              f"heads={gtrxl_num_heads} window={gtrxl_memory_len}")


class MambaActorCritic(_PackedStateActorCritic):
    """Selective state-space memory (pure PyTorch, sequential scan)."""

    def __init__(self, obs, obs_groups, num_actions, mamba_d_model: int = 64, mamba_num_layers: int = 2,
                 mamba_d_state: int = 16, mamba_d_conv: int = 4, mamba_expand: int = 2, **kwargs):
        super().__init__(obs, obs_groups, num_actions, mamba_d_model, **kwargs)
        na, nc = _obs_dims(obs, obs_groups)
        self.memory_a = MambaMemory(na, mamba_d_model, mamba_num_layers, mamba_d_state, mamba_d_conv, mamba_expand)
        self.memory_c = MambaMemory(nc, mamba_d_model, mamba_num_layers, mamba_d_state, mamba_d_conv, mamba_expand)
        print(f"[MambaActorCritic] d_model={mamba_d_model} layers={mamba_num_layers} d_state={mamba_d_state}")


class xLSTMActorCritic(_PackedStateActorCritic):
    """xLSTM memory built from sLSTM cells."""

    def __init__(self, obs, obs_groups, num_actions, xlstm_hidden_dim: int = 128, xlstm_num_layers: int = 2,
                 **kwargs):
        super().__init__(obs, obs_groups, num_actions, xlstm_hidden_dim, **kwargs)
        na, nc = _obs_dims(obs, obs_groups)
        self.memory_a = xLSTMMemory(na, xlstm_hidden_dim, xlstm_num_layers)
        self.memory_c = xLSTMMemory(nc, xlstm_hidden_dim, xlstm_num_layers)
        print(f"[xLSTMActorCritic] hidden={xlstm_hidden_dim} layers={xlstm_num_layers}")


class _EncodedGRUMemory(Memory):
    """POPGym's outer model around a GRU (Morad et al., ICLR 2023, appendix A.1): observation -> Linear(128) +
    LeakyReLU -> GRU(256) -> Linear(128). The GRU state is a plain tensor, so rsl_rl's own storage handles it."""

    def __init__(self, input_size: int, enc_dim: int = 128, hidden_size: int = 256, out_dim: int = 128):
        super().__init__(enc_dim, type="gru", num_layers=1, hidden_size=hidden_size)
        self.enc = nn.Sequential(nn.Linear(input_size, enc_dim), nn.LeakyReLU())
        self.out = nn.Linear(hidden_size, out_dim)

    def forward(self, input, masks=None, hidden_states=None):
        return self.out(super().forward(self.enc(input), masks, hidden_states))


class PopGymGRUActorCritic(ActorCriticRecurrent):
    """GRU with POPGym's input encoder and 256-dim state; heads, noise and PPO unchanged (heads still get
    rnn_hidden_dim = 128 values). Separate actor / critic memories as in every other arm."""

    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        kwargs["rnn_type"] = "gru"
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        na, nc = _obs_dims(obs, obs_groups)
        out = kwargs.get("rnn_hidden_dim", 128)
        self.memory_a = _EncodedGRUMemory(na, out_dim=out)
        self.memory_c = _EncodedGRUMemory(nc, out_dim=out)
        print(f"[PopGymGRUActorCritic] Linear({na}->128)+LeakyReLU -> GRU(256) -> Linear(256->{out})")


# ───────────────────────────────────────────────────────────────────
# Shared outer model (memory_cores.py): front end -> core -> 128 -> heads, equal-parameter cores
# ───────────────────────────────────────────────────────────────────

from memory_cores import FRONT_DIM, FrontEndRNNMemory, GTrXLCore, MambaCore, xLSTMCore  # noqa: E402


class RNNCoreActorCritic(ActorCriticRecurrent):
    """LSTM / GRU core behind the shared front end; heads get FRONT_DIM values."""

    def __init__(self, obs, obs_groups, num_actions, core_hidden_dim: int = 128, **kwargs):
        kwargs["rnn_hidden_dim"] = FRONT_DIM
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        na, nc = _obs_dims(obs, obs_groups)
        rnn_type = kwargs.get("rnn_type", "lstm")
        self.memory_a = FrontEndRNNMemory(na, rnn_type, core_hidden_dim)
        self.memory_c = FrontEndRNNMemory(nc, rnn_type, core_hidden_dim)
        print(f"[RNNCoreActorCritic] front end {na}->{FRONT_DIM} ELU, {rnn_type.upper()}({core_hidden_dim})")


class GTrXLCoreActorCritic(_PackedStateActorCritic):
    def __init__(self, obs, obs_groups, num_actions, core_dim: int = 128, core_heads: int = 4,
                 core_memory_len: int = 128, **kwargs):
        super().__init__(obs, obs_groups, num_actions, FRONT_DIM, **kwargs)
        na, nc = _obs_dims(obs, obs_groups)
        self.memory_a = GTrXLCore(na, core_dim, core_heads, core_memory_len)
        self.memory_c = GTrXLCore(nc, core_dim, core_heads, core_memory_len)
        print(f"[GTrXLCoreActorCritic] front end {na}->{FRONT_DIM} ELU, GTrXL dim={core_dim} heads={core_heads} "
              f"window={core_memory_len}")


class MambaCoreActorCritic(_PackedStateActorCritic):
    def __init__(self, obs, obs_groups, num_actions, core_dim: int = 128, core_d_state: int = 16,
                 core_d_conv: int = 4, core_expand: int = 2, **kwargs):
        super().__init__(obs, obs_groups, num_actions, FRONT_DIM, **kwargs)
        na, nc = _obs_dims(obs, obs_groups)
        self.memory_a = MambaCore(na, core_dim, core_d_state, core_d_conv, core_expand)
        self.memory_c = MambaCore(nc, core_dim, core_d_state, core_d_conv, core_expand)
        print(f"[MambaCoreActorCritic] front end {na}->{FRONT_DIM} ELU, Mamba d_model={core_dim} "
              f"d_state={core_d_state} expand={core_expand}")


class xLSTMCoreActorCritic(_PackedStateActorCritic):
    def __init__(self, obs, obs_groups, num_actions, core_dim: int = 128, core_heads: int = 4, **kwargs):
        super().__init__(obs, obs_groups, num_actions, FRONT_DIM, **kwargs)
        na, nc = _obs_dims(obs, obs_groups)
        self.memory_a = xLSTMCore(na, core_dim, core_heads)
        self.memory_c = xLSTMCore(nc, core_dim, core_heads)
        print(f"[xLSTMCoreActorCritic] front end {na}->{FRONT_DIM} ELU, xLSTM[1:1] (mLSTM + sLSTM) d={core_dim} "
              f"heads={core_heads}")
