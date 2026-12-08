"""Reproduces the 40 tiered test conditions of the 12 m arena and checks them against
evaluate_conditions.TIER_CONDITIONS.

Factors: victims {3,6,9,12} (mission 20 s per victim, battery mission - 10 s), obstacles {4,6,8}, wind x{1,2,3} of the
training wind, camera {clear, mild fog, severe fog}, positioning {fixes ~1 s, training (1-3 s + blackouts), ~4 s,
never}.
  easy / moderate / hard: difficulty points victims 0-3, obstacles 0-2, wind 0-2, camera 0-2, positioning 0-2
    (1 s / training / 4 s); tiers 0-2 / 3-5 / 6-8; "never" excluded; easy always contains the training setting.
  combined: >= 1 factor at its lowest level, >= 1 at its highest ("never" is the highest positioning), >= 1 at a middle
    level, >= 3 factors at an extreme; picked so every factor's lowest and highest level appear >= 3 times.
10 per tier, drawn with random.Random(20261023) (the selection seed; the TEST seed is 6, evaluate_sar.py --seed 6).
    python scripts/uav_research/make_tier_conditions.py
"""
import itertools
import random

V = {3: 0, 6: 1, 9: 2, 12: 3}
O = {4: 0, 6: 1, 8: 2}
W = {"x1": 0, "x2": 1, "x3": 2}
C = {"clear": 0, "mild": 1, "severe": 2}


def tiers_easy_moderate_hard():
    P = {"1s": 0, "train": 1, "4s": 2, "never": 4}
    allc = [(v, o, w, c, p) for v in V for o in O for w in W for c in C for p in P]
    score = lambda t: V[t[0]] + O[t[1]] + W[t[2]] + C[t[3]] + P[t[4]]  # noqa: E731
    rng = random.Random(20261023)
    out = {}
    for name, lo, hi in [("easy", 0, 2), ("moderate", 3, 5), ("hard", 6, 8), ("super hard", 9, 99)]:
        pool = [t for t in allc if lo <= score(t) <= hi and (t[4] != "never" or name == "super hard")]
        must = [(3, 4, "x1", "clear", "train")] if name == "easy" else []
        pool = [t for t in pool if t not in must]
        chosen = list(must)
        rng.shuffle(pool)
        while len(chosen) < 10:
            best = max(pool, key=lambda t: min([sum(a != b for a, b in zip(t, c)) for c in chosen] or [5])
                       + rng.random() * 0.1)
            chosen.append(best)
            pool.remove(best)
        out[name] = sorted(chosen, key=score)
    return {k: out[k] for k in ("easy", "moderate", "hard")}


def tier_combined():
    F = [[3, 6, 9, 12], [4, 6, 8], ["x1", "x2", "x3"], ["clear", "mild", "severe"], ["1s", "train", "4s", "never"]]
    allc = list(itertools.product(*F))
    lvl = lambda t, i: F[i].index(t[i])  # noqa: E731
    is_min = lambda t, i: lvl(t, i) == 0  # noqa: E731
    is_max = lambda t, i: lvl(t, i) == len(F[i]) - 1  # noqa: E731
    is_mid = lambda t, i: 0 < lvl(t, i) < len(F[i]) - 1  # noqa: E731
    pool = [t for t in allc if any(is_min(t, i) for i in range(5)) and any(is_max(t, i) for i in range(5))
            and any(is_mid(t, i) for i in range(5)) and sum(is_min(t, i) or is_max(t, i) for i in range(5)) >= 3]
    rng = random.Random(20261023)
    rng.shuffle(pool)
    chosen = []

    def gain(t):
        cov = 0
        for i in range(5):
            for test in (is_min, is_max):
                have = sum(test(c, i) for c in chosen)
                if test(t, i) and have < 3:
                    cov += 3 - have
        return cov * 2 + min([sum(a != b for a, b in zip(t, c)) for c in chosen] or [5]) + rng.random() * 0.1

    while len(chosen) < 10:
        b = max(pool, key=gain)
        chosen.append(b)
        pool.remove(b)
    return chosen


def all_tiers():
    t = tiers_easy_moderate_hard()
    t["combined"] = tier_combined()
    return t


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from evaluate_conditions import TIER_SPECS
    t = all_tiers()
    ok = all(TIER_SPECS[k] == t[k] for k in t)
    for k, v in t.items():
        print(k)
        for i, c in enumerate(v, 1):
            print(f"  {k[:4]}{i:02d}: victims {c[0]:2d} obstacles {c[1]} wind {c[2]} camera {c[3]:6s} positioning {c[4]}")
    print("matches evaluate_conditions.TIER_SPECS:", ok)
