# Learning-rate replay schedules (Arena12)

`<l2>_ppo_median_lr.npy` holds 1500 values, one learning rate per training iteration.

Source: the plain-PPO runs `sar_arena12_<l2>_ppo`, seeds 1-5. Their `Loss/learning_rate` (TensorBoard, logged at the
end of each iteration) is read from `logs/analysis/paper_figures/_tb_cache.npz`.

Construction:
1. Take the median over the five seeds of log(learning rate) at each iteration.
2. Smooth it with a centred 25-iteration moving average in log space (the window of the learning-curve figures).
3. Exponentiate.

The adaptive rule moves the rate by factors of 1.5 every mini-batch, so the raw per-iteration median jumps between
1e-5 and 1e-2. The smoothed curve is the typical step-size trajectory of PPO for that network, without those spikes.

Used by the `ppo_floor05_lrreplay` control arm (rsl_rl_grid_cfg.CONTROL_ARMS): noise floor 0.5 at plain PPO's step
size, run with schedule='fixed' and the value of iteration k replayed in update k. Control set 1.
