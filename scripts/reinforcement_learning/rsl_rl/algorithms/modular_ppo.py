# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Modular PPO: one algorithm class whose L1 modifications are independent switches.

The study design needs every L1 arm to run from the same code path so that the
only difference between two arms is the switch under test (Engstrom et al. 2020 objection).

Switches (all OFF reproduces stock rsl_rl 3.0.1 PPO exactly):

  min_noise_std : float | None
      None  -> stock behaviour (the learnable per-action noise std is unbounded below).
      s > 0 -> after every optimizer step the noise std of each action is clamped to >= s. Shared by all
               arms (not a switch under test). Reason (indoor pilots): with stock PPO an LSTM drove
               one action's std to ~0.001, so tiny mean changes gave a KL far above 2 x desired_kl, the adaptive
               learning rate fell to its 1e-5 floor and learning stopped; MLP stds stayed at 0.19-0.44.

  max_noise_std : float | None
      None  -> stock behaviour (unbounded above).
      s > 0 -> after every optimizer step the noise std of each action is clamped to <= s. Mechanism control only:
      caps the MLP's noise std, which grows to 4-7 under dual-clip + lambda schedule.

  dual_clip_param : float | None
      None  -> standard clipped surrogate.
      c > 1 + clip_param -> dual-clip surrogate. For A < 0 the objective is additionally
      lower-bounded by c*A, which caps the otherwise unbounded loss when the ratio is large.
        A <  0:  L = max(min(r*A, clip(r, 1-eps, 1+eps)*A), c*A)
        A >= 0:  L = min(r*A, clip(r, 1-eps, 1+eps)*A)
      Attribution usually given: Ye et al., "Mastering Complex Control in MOBA Games with
      Deep Reinforcement Learning", AAAI 2020 (arXiv:1912.09729).

  lam_schedule : "constant" | "linear"
      "constant" -> GAE uses the scalar `lam` (stock behaviour).
      "linear"   -> lam is moved linearly from lam_start to lam_end over lam_schedule_iters
                    iterations. This schedule is memory-blind (it depends on the iteration
                    only), so it is an L1 arm, not a memory-coupled mechanism.

  Per-timestep lambda hook:
      `lambda_per_step()` may return a [T, num_envs, 1] tensor; if it does, GAE is computed
      with a per-step lambda. The default returns None (scalar path). A state-dependent
      lambda (e.g. from recurrent-state uncertainty) should override only this method.

Mechanism diagnostics are stored in `self.diagnostics`
after every update and logged by ModularOnPolicyRunner under "Mechanism/*":
  lam, clip_frac, dual_clip_frac, approx_kl, ratio_max, explained_variance, nonfinite_skips.

Non-finite guard (same for every arm): a mini-batch whose loss or gradient norm is NaN/inf is not
applied (no optimizer step) and is counted in `nonfinite_skips`. It is a no-op whenever all values are finite, so runs
that never produced a NaN are unchanged; without it one such mini-batch writes NaN into every weight and ends the run.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn

from rsl_rl.algorithms.ppo import PPO

from .packed_state_storage import PackedStateRolloutStorage


class ModularPPO(PPO):
    """PPO with independently switchable dual-clip and lambda schedule."""

    def __init__(
        self,
        policy,
        dual_clip_param: float | None = None,
        lam_schedule: str = "constant",
        lam_start: float | None = None,
        lam_end: float | None = None,
        lam_schedule_iters: int | None = None,
        min_noise_std: float | None = None,
        max_noise_std: float | None = None,
        lr_schedule_file: str | None = None,
        **kwargs,
    ):
        super().__init__(policy, **kwargs)
        self.min_noise_std = min_noise_std
        self.max_noise_std = max_noise_std

        # -- learning-rate replay (mechanism control): the learning rate of iteration k is taken from a
        #    recorded per-iteration schedule (e.g. the median over seeds of the KL-adaptive learning rate of the same
        #    network under plain PPO), so a run can differ from PPO in one switch (here the noise floor) while keeping
        #    PPO's step size. Requires schedule != "adaptive" (the KL rule would overwrite it).
        self.lr_replay = None
        if lr_schedule_file is not None:
            import numpy as np

            if not os.path.isfile(lr_schedule_file):
                raise FileNotFoundError(f"lr_schedule_file not found: {lr_schedule_file}")
            if self.schedule == "adaptive":
                raise ValueError("lr_schedule_file needs schedule='fixed' (the adaptive KL rule would overwrite it).")
            self.lr_replay = np.asarray(np.load(lr_schedule_file), dtype=float).ravel()
            if self.lr_replay.size == 0 or not np.all(np.isfinite(self.lr_replay)) or np.any(self.lr_replay <= 0):
                raise ValueError(f"lr_schedule_file {lr_schedule_file} must hold positive finite values")
            self._set_lr(float(self.lr_replay[0]))
            print(f"[ModularPPO] learning-rate replay from {lr_schedule_file} ({self.lr_replay.size} iterations, "
                  f"{self.lr_replay[0]:.2e} -> {self.lr_replay[-1]:.2e})", flush=True)

        # -- dual clip
        if dual_clip_param is not None and dual_clip_param <= 1.0 + self.clip_param:
            raise ValueError(
                f"dual_clip_param ({dual_clip_param}) must be > 1 + clip_param ({1.0 + self.clip_param:.2f}),"
                " otherwise it binds inside the trust region. Use None to disable dual-clip."
            )
        self.dual_clip_param = dual_clip_param

        # -- lambda schedule
        if lam_schedule not in ("constant", "linear"):
            raise ValueError(f"Unknown lam_schedule '{lam_schedule}'. Expected 'constant' or 'linear'.")
        self.lam_schedule = lam_schedule
        self.lam_start = self.lam if lam_start is None else lam_start
        self.lam_end = self.lam if lam_end is None else lam_end
        self.lam_schedule_iters = lam_schedule_iters  # filled by the runner if None
        if lam_schedule == "linear":
            self.lam = self.lam_start
        # iteration counter used by the schedule (kept in sync with the runner, resume-safe)
        self.iteration = 0

        self.diagnostics: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------------

    def init_storage(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape):
        # Custom memories (GTrXL / xLSTM / Mamba) keep a state that is larger than an LSTM's and not
        # always [layers, batch, hidden]. They opt in to storage that keeps the state at rollout start only.
        storage_cls = (
            PackedStateRolloutStorage if getattr(self.policy, "packed_recurrent_state", False) else None
        )
        if storage_cls is None:
            super().init_storage(training_type, num_envs, num_transitions_per_env, obs, actions_shape)
        else:
            self.storage = storage_cls(
                training_type, num_envs, num_transitions_per_env, obs, actions_shape, self.device
            )

    # ------------------------------------------------------------------
    # Returns / GAE
    # ------------------------------------------------------------------

    def _clamp_noise_std(self):
        lo, hi = self.min_noise_std, self.max_noise_std
        with torch.no_grad():
            if getattr(self.policy, "noise_std_type", "scalar") == "log":
                log = lambda v: None if v is None else math.log(v)  # noqa: E731
                self.policy.log_std.clamp_(min=log(lo), max=log(hi))
            else:
                self.policy.std.clamp_(min=lo, max=hi)

    def _scheduled_lambda(self) -> float:
        if self.lam_schedule == "constant":
            return self.lam
        total = self.lam_schedule_iters if self.lam_schedule_iters else 1
        progress = min(1.0, self.iteration / max(total - 1, 1))
        return self.lam_start + progress * (self.lam_end - self.lam_start)

    def lambda_per_step(self) -> torch.Tensor | None:
        """Override to return a [T, num_envs, 1] lambda tensor. None -> scalar self.lam."""
        return None

    def compute_returns(self, obs):
        self.lam = self._scheduled_lambda()
        self.iteration += 1
        lam_t = self.lambda_per_step()
        if lam_t is None:
            # exact stock path
            super().compute_returns(obs)
            self.diagnostics["lam"] = float(self.lam)
            return
        last_values = self.policy.evaluate(obs).detach()
        self._compute_returns_per_step_lambda(last_values, lam_t)
        self.diagnostics["lam"] = float(lam_t.mean())

    def _compute_returns_per_step_lambda(self, last_values: torch.Tensor, lam_t: torch.Tensor):
        """GAE with lambda_t of shape [T, N, 1]: A_t = delta_t + gamma * lambda_t * A_{t+1}."""
        st = self.storage
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            next_is_not_terminal = 1.0 - st.dones[step].float()
            delta = st.rewards[step] + next_is_not_terminal * self.gamma * next_values - st.values[step]
            advantage = delta + next_is_not_terminal * self.gamma * lam_t[step] * advantage
            st.returns[step] = advantage + st.values[step]
        st.advantages = st.returns - st.values
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    # ------------------------------------------------------------------
    # Update (mirrors rsl_rl 3.0.1 PPO.update; changes are marked MODULAR)
    # ------------------------------------------------------------------

    def _dump_nonfinite(self, v):
        """Says which part was non-finite and saves the mini-batch + weights (before the step) for an offline replay."""
        fin = lambda t: bool(torch.isfinite(t).all())  # noqa: E731
        bad = sorted({n.split(".")[0] + "." + n.split(".")[1] if "." in n else n
                      for n, p in self.policy.named_parameters() if p.grad is not None and not fin(p.grad)})
        print(f"[ModularPPO] first non-finite mini-batch: loss {fin(v['loss'])} surrogate {fin(v['surrogate_loss'])} "
              f"value {fin(v['value_loss'])} entropy {fin(v['entropy_batch'])} | mu {fin(v['mu_batch'])} "
              f"sigma {fin(v['sigma_batch'])} value_out {fin(v['value_batch'])} ratio {fin(v['ratio'])} "
              f"adv {fin(v['advantages_batch'])} | grad norm {v['grad_norm'].item()} | non-finite grads in: {bad}",
              flush=True)
        try:
            d = os.path.join("logs", "rsl_rl", "_nonfinite"); os.makedirs(d, exist_ok=True)
            f = os.path.join(d, f"pid{os.getpid()}.pt")
            keys = ["obs_batch", "actions_batch", "target_values_batch", "advantages_batch", "returns_batch",
                    "old_actions_log_prob_batch", "old_mu_batch", "old_sigma_batch", "hid_states_batch", "masks_batch"]
            self.optimizer.zero_grad()
            torch.save({"batch": {k: v[k] for k in keys}, "policy": self.policy.state_dict(),
                        "learning_rate": self.learning_rate}, f)
            print(f"[ModularPPO] dumped to {f}", flush=True)
        except Exception as e:  # never stop training for a debug dump
            print(f"[ModularPPO] dump failed: {e}", flush=True)

    def _set_lr(self, lr: float):
        self.learning_rate = lr
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def update(self):  # noqa: C901
        if self.lr_replay is not None:  # compute_returns has already advanced self.iteration to k + 1
            k = min(max(self.iteration - 1, 0), self.lr_replay.size - 1)
            self._set_lr(float(self.lr_replay[k]))
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        # MODULAR: diagnostics accumulators
        mean_clip_frac = 0.0
        mean_dual_clip_frac = 0.0
        mean_approx_kl = 0.0
        ratio_max = 0.0
        nonfinite_skips = 0
        # MODULAR: critic explained variance on the data about to be fitted
        with torch.no_grad():
            returns = self.storage.returns.flatten()
            values = self.storage.values.flatten()
            var_ret = returns.var()
            explained_variance = (1.0 - (returns - values).var() / var_ret).item() if var_ret > 1e-8 else 0.0

        if self.rnd:
            mean_rnd_loss = 0
        else:
            mean_rnd_loss = None
        if self.symmetry:
            mean_symmetry_loss = 0
        else:
            mean_symmetry_loss = None

        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
        ) in generator:
            num_aug = 1
            original_batch_size = obs_batch.batch_size[0]

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            if self.symmetry and self.symmetry["use_data_augmentation"]:
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch, actions=actions_batch, env=self.symmetry["_env"]
                )
                num_aug = int(obs_batch.batch_size[0] / original_batch_size)
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            self.policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            log_ratio = actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
            ratio = torch.exp(log_ratio)
            adv = torch.squeeze(advantages_batch)
            surrogate = -adv * ratio
            surrogate_clipped = -adv * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            per_sample_loss = torch.max(surrogate, surrogate_clipped)
            # MODULAR: dual clip (negated objective, so the bound is an upper bound on the loss)
            if self.dual_clip_param is not None:
                dual_bound = -self.dual_clip_param * adv
                neg_adv = adv < 0
                dual_fired = neg_adv & (dual_bound < per_sample_loss)
                per_sample_loss = torch.where(neg_adv, torch.min(per_sample_loss, dual_bound), per_sample_loss)
                mean_dual_clip_frac += dual_fired.float().mean().item()
            surrogate_loss = per_sample_loss.mean()

            # MODULAR: diagnostics
            with torch.no_grad():
                mean_clip_frac += ((ratio - 1.0).abs() > self.clip_param).float().mean().item()
                mean_approx_kl += ((ratio - 1.0) - log_ratio).mean().item()
                ratio_max = max(ratio_max, ratio.max().item())

            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            if self.symmetry:
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(obs=obs_batch, actions=None, env=self.symmetry["_env"])
                    num_aug = int(obs_batch.shape[0] / original_batch_size)
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            if self.rnd:
                with torch.no_grad():
                    rnd_state_batch = self.rnd.get_rnd_state(obs_batch[:original_batch_size])
                    rnd_state_batch = self.rnd.state_normalizer(rnd_state_batch)
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            self.optimizer.zero_grad()
            loss.backward()
            if self.rnd:
                self.rnd_optimizer.zero_grad()  # type: ignore
                rnd_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            grad_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            if not torch.isfinite(loss.detach() + grad_norm):  # MODULAR: non-finite guard (see module docstring)
                nonfinite_skips += 1
                if not getattr(self, "_nonfinite_dumped", False):  # first one per process: report + dump for replay
                    self._nonfinite_dumped = True
                    self._dump_nonfinite(locals())
                self.optimizer.zero_grad()
                if self.rnd_optimizer:
                    self.rnd_optimizer.zero_grad()
                continue
            self.optimizer.step()
            if self.min_noise_std is not None or self.max_noise_std is not None:  # MODULAR: noise floor (all arms) / cap
                self._clamp_noise_std()
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        self.storage.clear()

        # MODULAR: diagnostics for the runner
        self.diagnostics.update({
            "clip_frac": mean_clip_frac / num_updates,
            "dual_clip_frac": mean_dual_clip_frac / num_updates,
            "approx_kl": mean_approx_kl / num_updates,
            "ratio_max": ratio_max,
            "explained_variance": explained_variance,
            "nonfinite_skips": nonfinite_skips,
        })
        if nonfinite_skips:
            print(f"[ModularPPO] non-finite loss/gradient: skipped {nonfinite_skips} of {num_updates} mini-batch updates",
                  flush=True)

        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        return loss_dict
