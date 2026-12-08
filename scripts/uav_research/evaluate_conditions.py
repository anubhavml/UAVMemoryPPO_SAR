"""Test conditions and CSV columns shared by evaluate_sar.py (policies) and evaluate_baselines.py (classical
baselines). No Isaac import, so it can be imported before the app is launched."""

from __future__ import annotations

# Harsher test conditions (training values: 4 obstacles, wind 0.1 x weight, detect_prob_max 0.8, false positives
# 0.02, dropout start 0.01 (~9% of the time silent), detection decays 0.15 per metre above 1 m).
FOG_MILD = dict(detect_prob_max=0.6, false_positive_prob=0.04, dropout_start_prob=0.02, detect_altitude_decay=0.25)
FOG_SEVERE = dict(detect_prob_max=0.4, false_positive_prob=0.06, dropout_start_prob=0.04, detect_altitude_decay=0.35)
BASE_CONDITIONS = {
    "nominal": {},
    "obstacles8": dict(num_obstacles=8),
    "obstacles12": dict(num_obstacles=12),
    "wind2x": dict(wind_std_frac_of_weight=0.2),
    "wind3x": dict(wind_std_frac_of_weight=0.3),
    "fog_mild": FOG_MILD,
    "fog_severe": FOG_SEVERE,
    "combined": dict(num_obstacles=8, wind_std_frac_of_weight=0.2, **FOG_MILD),
    "combined_worst": dict(num_obstacles=12, wind_std_frac_of_weight=0.3, **FOG_SEVERE),
}
# every base condition with 3 victims (training), 5 victims (same 60 s mission, 50 s battery) and 8 victims
# (mission 120 s, battery 110 s at hover; also tests episodes twice as long as in training): 27 conditions
VICTIMS = {"": {}, "_v5": dict(num_victims=5),
           "_v8": dict(num_victims=8, episode_length_s=120.0, battery_endurance_s=110.0)}
CONDITIONS = {f"{name}{suffix}": {**base, **extra} for suffix, extra in VICTIMS.items()
              for name, base in BASE_CONDITIONS.items()}
FIELDS = ["run_dir", "cell", "l2", "l1", "seed", "condition", "env_overrides", "episodes", "success_rate",
          "victims_found_frac", "victims_detected_frac", "coverage_frac", "collision_rate", "out_of_bounds_rate",
          "battery_depleted_rate", "episode_length_s", "false_positives_per_episode", "time_to_first_detection_s"]


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


# Arena-scale check (Stage A, baselines only). Everything as in the 12 m arena (5 m ceiling, detection model, fix
# every 2 s, wind, 8 x 3 m range beams, home 1 m inside the bottom edge, obstacle DENSITY of 4 per 144 m^2); only the
# arena size and the UAV's speed and battery change, to a PX4/Pixhawk quadcopter of the Holybro X500 V2 class:
# ~18 min hover endurance (Holybro spec, no additional payload; DEXI quotes 10-15 min), 12 m/s max horizontal speed (PX4 MPC_XY_VEL_MAX default);
# mission = 1.2 x battery as in the 12 m arena (60 s / 50 s), so the battery stays the binding limit. The coverage map is coarser (metric only; a 1 m grid does not fit in memory at km scale).
def scale_overrides(area: float) -> dict:
    return dict(
        area_size=area, home_offset_y=-(area / 2 - 1.0), coverage_cell_size=area / 48,
        num_obstacles=int(round(4 * (area / 12.0) ** 2)),
        max_speed_xy=12.0, battery_endurance_s=1080.0, episode_length_s=1296.0,
    )


SCALE_ENVS = {100.0: 512, 500.0: 256, 1000.0: 128, 2000.0: 128}  # fewer envs where 10^4-10^5 pillars per env
SCALES = {f"scale{int(a)}{v}": {**scale_overrides(a), **extra}
          for a in SCALE_ENVS for v, extra in (("", {}), ("_v10", dict(num_victims=10)))}

# Outdoor large-area task (Isaac-UAV-SAR-Outdoor{300,500,700}-Direct-v0). Nominal = 3 victims,
# SBAS GNSS (about 1 m), obstacle density drawn per episode in [1/36, 1/12] per m^2. Test conditions:
OUTDOOR_CONDITIONS = {
    "outdoor_v8": dict(num_victims=8),
    "outdoor_spp": dict(gnss_mode="spp"),  # standalone GNSS, 2-5 m (harder)
    "outdoor_rtk": dict(gnss_mode="rtk"),  # RTK, 1-3 cm (near-true position)
    "outdoor_dense": dict(obstacle_density=(1.0 / 12.0, 1.0 / 12.0)),  # always the densest obstacle field
}
CONDITIONS.update(OUTDOOR_CONDITIONS)
# Localisation conditions for the 12 m arena with irregular fixes (Isaac-UAV-SAR-Arena12-Direct-v0; training: random
# 1-3 s gaps, 10 % blackouts of 4-6 s). Same settings as the indoor fix1s / fix4s / nofix; position_fix_interval
# is set explicitly so the irregular schedule is used whatever the task's default.
POSITIONING_CONDITIONS = {
    "fix1s": dict(position_fix_interval=0, fix_gap_s=(0.5, 1.5)),  # mean gap 1 s (blackouts unchanged)
    "fix4s": dict(position_fix_interval=0, fix_gap_s=(2.0, 6.0)),  # mean gap 4 s
    "nofix": dict(position_fix_interval=1),  # drifting odometry, never corrected
}
CONDITIONS.update(POSITIONING_CONDITIONS)

# Indoor building task (Isaac-UAV-SAR-Indoor15-Direct-v0).
# Training: 4 victims, debris counts as in the env cfg, drafts 5 % of weight, irregular fixes (mean 2 s), 120 s battery
# with return-to-home. 27 conditions = 9 settings x {4 victims, 6 victims (same time), 10 victims (battery 264 s,
# episode 290 s: about the 2.2x / 2x stretch of the 12 m task's _v8)}, plus extra checks (nominal, 4 victims).
INDOOR_BASE = {
    "nominal": {},
    "debris1.5": dict(debris_scale=1.5),
    "debris2": dict(debris_scale=2.0),
    "drafts2x": dict(wind_std_frac_of_weight=0.10),
    "drafts3x": dict(wind_std_frac_of_weight=0.15),
    "fog_mild": FOG_MILD,
    "fog_severe": FOG_SEVERE,
    "combined": dict(debris_scale=1.5, wind_std_frac_of_weight=0.10, **FOG_MILD),
    "combined_worst": dict(debris_scale=2.0, wind_std_frac_of_weight=0.15, **FOG_SEVERE),
}
INDOOR_VICTIMS = {"": {}, "_v6": dict(num_victims=6),
                  "_v10": dict(num_victims=10, episode_length_s=290.0, battery_endurance_s=264.0)}
INDOOR_EXTRA = {
    "narrow_doors": dict(door_width=(0.9, 0.9)),
    "fix1s": dict(fix_gap_s=(0.5, 1.5)),  # mean gap 1 s (blackouts unchanged)
    "fix4s": dict(fix_gap_s=(2.0, 6.0)),  # mean gap 4 s
    "nofix": dict(position_fix_interval=1),  # drifting odometry, never corrected
    "rooms2": dict(rooms_prob_three=0.0),
    "rooms3": dict(rooms_prob_three=1.0),
}
INDOOR_CONDITIONS = {f"indoor_{name}{suffix}": {**base, **extra} for suffix, extra in INDOOR_VICTIMS.items()
                     for name, base in INDOOR_BASE.items()}
INDOOR_CONDITIONS.update({f"indoor_{name}": v for name, v in INDOOR_EXTRA.items()})
CONDITIONS.update(INDOOR_CONDITIONS)
# extra per-episode columns of the indoor task (written only for Indoor tasks, so older CSVs keep their header)
INDOOR_FIELDS = ["found_frac_home_room", "found_frac_other_rooms", "found_frac_under_table", "reached_other_room",
                 "rooms_visited"]

# ── Tiered test set for the 12 m arena rerun (Isaac-UAV-SAR-Arena12-Direct-v0) ──────────────────
# 10 easy + 10 moderate + 10 hard + 10 combined (mixed lowest / middle / highest levels). Selection rule and seed:
# scripts/uav_research/make_tier_conditions.py (selection seed 20261023; the TEST seed is 6). Names: t_<tier><nn>.
# Mission = 20 s per victim (training: 3 victims, 60 s), battery = mission - 10 s (training 50 s). Wind relative to the
# training 0.1 x weight. Positioning: 1s = fixes every 0.5-1.5 s, train = 1-3 s (+10 % blackouts of 4-6 s), 4s = 2-6 s,
# never = drifting odometry only.
TIER_SPECS = {
    "easy": [(3, 4, "x1", "clear", "train"), (3, 4, "x2", "mild", "1s"), (6, 6, "x1", "clear", "1s"),
             (3, 6, "x2", "clear", "1s"), (9, 4, "x1", "clear", "1s"), (3, 4, "x3", "clear", "1s"),
             (6, 4, "x1", "mild", "1s"), (3, 6, "x1", "mild", "1s"), (3, 8, "x1", "clear", "1s"),
             (6, 4, "x2", "clear", "1s")],
    "moderate": [(3, 6, "x2", "clear", "train"), (12, 4, "x1", "clear", "1s"), (6, 6, "x1", "severe", "1s"),
                 (6, 4, "x2", "mild", "train"), (6, 8, "x1", "clear", "train"), (9, 4, "x1", "mild", "4s"),
                 (3, 8, "x3", "mild", "1s"), (9, 6, "x3", "clear", "1s"), (3, 4, "x2", "severe", "4s"),
                 (6, 4, "x3", "clear", "4s")],
    "hard": [(12, 4, "x3", "clear", "train"), (3, 8, "x2", "severe", "train"), (6, 8, "x3", "mild", "1s"),
             (12, 6, "x1", "severe", "1s"), (12, 8, "x2", "clear", "1s"), (9, 6, "x2", "mild", "4s"),
             (6, 6, "x3", "severe", "train"), (12, 8, "x1", "mild", "train"), (12, 4, "x2", "severe", "4s"),
             (9, 8, "x3", "clear", "4s")],
    "combined": [(12, 6, "x3", "clear", "never"), (3, 8, "x1", "severe", "train"), (6, 4, "x3", "severe", "1s"),
                 (3, 4, "x2", "clear", "never"), (12, 8, "x1", "mild", "1s"), (9, 8, "x3", "clear", "1s"),
                 (12, 4, "x1", "severe", "4s"), (3, 6, "x1", "mild", "never"), (3, 8, "x3", "mild", "4s"),
                 (12, 4, "x3", "mild", "train")],
}
_TIER_WIND = {"x1": 0.1, "x2": 0.2, "x3": 0.3}
_TIER_CAMERA = {"clear": {}, "mild": FOG_MILD, "severe": FOG_SEVERE}
_TIER_POS = {"1s": dict(position_fix_interval=0, fix_gap_s=(0.5, 1.5)), "train": dict(position_fix_interval=0),
             "4s": dict(position_fix_interval=0, fix_gap_s=(2.0, 6.0)), "never": dict(position_fix_interval=1)}
_TIER_TAG = {"easy": "easy", "moderate": "mod", "hard": "hard", "combined": "comb"}


def _tier_overrides(v, o, w, c, p):
    return dict(num_victims=v, episode_length_s=20.0 * v, battery_endurance_s=20.0 * v - 10.0, num_obstacles=o,
                wind_std_frac_of_weight=_TIER_WIND[w], **_TIER_CAMERA[c], **_TIER_POS[p])


TIER_CONDITIONS = {f"t_{_TIER_TAG[t]}{i:02d}": _tier_overrides(*spec)
                   for t, specs in TIER_SPECS.items() for i, spec in enumerate(specs, 1)}
CONDITIONS.update(TIER_CONDITIONS)

# ── 15 m arena test ─────────────────────────────────────────────────────────────────────────────
# The 5 conditions chosen by select_arena15_conditions.py from the 12 m test results, re-run with
# every trained model in a 15 m arena. Each keeps its own 12 m settings except: area 15 m; home 1 m inside the bottom
# edge as in training (y = -6.5); mission time and battery x (15/12)^2 = 1.5625 (same time per m^2). Victim and obstacle
# counts unchanged (new random layouts over the larger area); the position fix is normalised by the arena half-size
# (the environment's default). Names: a15_<12 m condition>.
ARENA15_SELECTED = ["t_mod06", "t_comb05", "t_hard08", "t_hard04", "t_easy05"]  # select_arena15_conditions.py output
_A15 = 15.0
_A15_TIME = (_A15 / 12.0) ** 2


def _arena15(cond: dict) -> dict:
    return {**cond, "area_size": _A15, "home_offset_y": -(_A15 / 2 - 1.0),
            "episode_length_s": cond["episode_length_s"] * _A15_TIME,
            "battery_endurance_s": cond["battery_endurance_s"] * _A15_TIME}


# Added, outside the selection rule: the training condition (t_easy01) at 15 m, so the 15 m result can be
# read separately for an easy condition (the 5 selected ones are those with the largest 12 m interaction)
ARENA15_EXTRA = ["t_easy01"]
ARENA15_CONDITIONS = {f"a15_{c[2:]}": _arena15(TIER_CONDITIONS[c]) for c in ARENA15_SELECTED + ARENA15_EXTRA}
CONDITIONS.update(ARENA15_CONDITIONS)
