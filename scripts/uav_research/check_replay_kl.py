"""Replay check for recurrent PPO: does the policy reproduce its rollout action distribution when the training step
replays the stored rollout, BEFORE any weight update? (It must: KL = 0 up to float error.)

Loads a trained run, collects rollouts with the normal runner, and before each update measures, over all mini-batches
of the first epoch with no gradient step, the KL between the recorded (rollout) and the replayed action distributions,
plus the mean |mu_rollout - mu_replay|. Then lets the normal update run.

    python scripts/uav_research/check_replay_kl.py --headless --run <run_dir> --cell lstm_ppo [--num_envs 2048]
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reinforcement_learning", "rsl_rl"))
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--run", required=True); p.add_argument("--cell", required=True)
p.add_argument("--task", default="Isaac-UAV-SAR-Indoor15-Direct-v0"); p.add_argument("--num_envs", type=int, default=2048)
p.add_argument("--iters", type=int, default=3); p.add_argument("--checkpoint", default="model_1499.pt")
p.add_argument("--fixed_lr", type=float, default=None, help="fixed learning rate (no adaptive schedule) for the test")
AppLauncher.add_app_launcher_args(p); args = p.parse_args(); app = AppLauncher(args).app
import gymnasium as gym, torch
import isaaclab_tasks  # noqa
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg
from runners.modular_runner import ModularOnPolicyRunner
cfg = parse_env_cfg(args.task, num_envs=args.num_envs); cfg.debug_vis = False
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
l2, l1 = args.cell.split("_", 1)
ac = load_cfg_from_registry(args.task, f"rsl_rl_{l2}_{l1}_cfg_entry_point")
ac.max_iterations = args.iters
agent_dict = ac.to_dict()
_saved = os.path.join(args.run, "params", "agent.yaml")  # the network the run was trained with
if os.path.exists(_saved):
    import yaml
    agent_dict["policy"] = dict(yaml.unsafe_load(open(_saved)).get("policy") or agent_dict["policy"])
runner = ModularOnPolicyRunner(env, agent_dict, log_dir=None, device=env.unwrapped.device)
runner.load(os.path.join(args.run, args.checkpoint))
alg = runner.alg
if args.fixed_lr is not None:
    alg.schedule = "fixed"; alg.learning_rate = args.fixed_lr
    for g in alg.optimizer.param_groups: g["lr"] = args.fixed_lr
orig_update = alg.update
def replay_kl():
    pol = alg.policy
    gen = (alg.storage.recurrent_mini_batch_generator(alg.num_mini_batches, 1) if pol.is_recurrent
           else alg.storage.mini_batch_generator(alg.num_mini_batches, 1))
    kls, dmu = [], []
    allmu, alld, allkl = [], [], []
    with torch.no_grad():
        for b in gen:
            obs_b, act_b, _, _, _, _, old_mu, old_sigma, hid, masks = b
            pol.act(obs_b, masks=masks, hidden_states=hid[0])
            mu, sigma = pol.action_mean[: old_mu.shape[0]], pol.action_std[: old_mu.shape[0]]
            kls.append(torch.sum(torch.log(sigma / old_sigma + 1e-5) + (old_sigma**2 + (old_mu - mu) ** 2) / (2 * sigma**2) - 0.5, -1).mean().item())
            dmu.append((old_mu - mu).abs().mean().item())
            klv = torch.sum(torch.log(sigma / old_sigma + 1e-5) + (old_sigma**2 + (old_mu - mu) ** 2) / (2 * sigma**2) - 0.5, -1)
            allmu.append(old_mu.reshape(-1, old_mu.shape[-1])); alld.append((old_mu - mu).abs().reshape(-1, mu.shape[-1])); allkl.append(klv.reshape(-1))
    M, D, K = torch.cat(allmu), torch.cat(alld), torch.cat(allkl)
    out = (M.abs() > 1).any(-1)
    q = lambda x, a: torch.quantile(x.float()[:1_000_000], a).item()  # noqa: E731
    print(f"STATS {args.cell}: |mu| p50 {q(M.abs().flatten(), 0.5):.2f} p99 {q(M.abs().flatten(), 0.99):.2f} max {M.abs().max():.1f}; "
          f"share of steps with a mean outside [-1,1]: {out.float().mean():.3f}; |mu shift| p99 {q(D.flatten(), 0.99):.3f} max {D.max():.2f}; "
          f"share of the KL from out-of-range steps: {(K[out].sum() / K.sum()).item():.3f}; KL from the top 1 % of steps: "
          f"{(torch.topk(K, max(1, len(K) // 100)).values.sum() / K.sum()).item():.3f}", flush=True)
    return sum(kls) / len(kls), sum(dmu) / len(dmu)
def checked_update():
    pol = alg.policy
    gen = (alg.storage.recurrent_mini_batch_generator(alg.num_mini_batches, 1) if pol.is_recurrent
           else alg.storage.mini_batch_generator(alg.num_mini_batches, 1))
    kls, dmu, sig = [], [], []
    with torch.no_grad():
        for b in gen:
            obs_b, act_b, _, _, _, _, old_mu, old_sigma, hid, masks = b
            pol.act(obs_b, masks=masks, hidden_states=hid[0])
            mu, sigma = pol.action_mean[: old_mu.shape[0]], pol.action_std[: old_mu.shape[0]]
            kl = torch.sum(torch.log(sigma / old_sigma + 1e-5) + (old_sigma**2 + (old_mu - mu) ** 2) / (2 * sigma**2) - 0.5, -1)
            kls.append(kl.mean().item()); dmu.append((old_mu - mu).abs().mean().item()); sig.append(old_sigma.mean().item())
    print(f"REPLAY {args.cell}: KL before any update = {sum(kls)/len(kls):.5f} (max over mini-batches {max(kls):.5f}); "
          f"mean |mu_rollout - mu_replay| = {sum(dmu)/len(dmu):.5f}; action std {sum(sig)/len(sig):.3f}; "
          f"lr now {alg.learning_rate:.1e}", flush=True)
    out = orig_update()
    k, m = replay_kl()
    print(f"AFTER {args.cell} lr={alg.learning_rate:.1e}: KL of the whole update = {k:.5f}; mean |mu shift| = {m:.4f}; "
          f"action std {alg.policy.action_std.mean().item():.3f}", flush=True)
    return out
alg.update = checked_update
runner.learn(num_learning_iterations=args.iters, init_at_random_ep_len=True)
sys.stdout.flush(); os._exit(0)
