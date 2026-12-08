"""Builds the data record of the paper (memory networks x PPO modification, 12 m area) for Zenodo.

    python scripts/uav_research/make_zenodo_package.py <output folder>

Every archive keeps paths relative to the repository root, so unzipping all of them in the root of a clone of the
code restores logs/... where the scripts expect it. The record holds no machine-specific information. Run folders lose
the start time that rsl_rl puts in front of their names, TensorBoard files lose the host name in theirs, the earlier
segments of resumed runs are numbered (<run>_part1, ...), and absolute paths and dates are removed from text files,
from the run_dir column of the test tables and from the strings stored in recorded episodes. PDF creation dates are
blanked. Code snapshots (git/), launcher logs, job queues and Blender scene files are left out.

Archives:
  figure_inputs.zip        test tables (CSV, JSON, text) of the five test folders, recorded episodes (raw/*.npz and
                           layouts.txt) of all 46 conditions, Isaac Sim frame and state of Fig. 1
  training_logs.zip        TensorBoard event files and configuration (params/) of the 215 policies and of the earlier
                           segments of resumed runs
  trained_policies.zip     final checkpoint model_1499.pt and configuration of the 215 policies
  test_per_episode.zip     per-episode test records (npz) behind the test tables
  episode_maps_videos.zip  episode maps, overviews, animations and Isaac Sim videos (46 conditions)
  blender_videos.zip       Blender renders (MP4), exported flights and stills
  training_videos.zip      Isaac Sim replays of 12 policies at checkpoints during training (MP4) and the intermediate
                           checkpoints they replay (model_1499.pt is in trained_policies.zip)

One or more archives can be rebuilt alone, keeping the others and updating SIZES.txt and SHA256SUMS.txt:

    python scripts/uav_research/make_zenodo_package.py <output folder> training_videos
"""

from __future__ import annotations

import getpass
import glob
import hashlib
import os
import re
import shutil
import socket
import sys
import zipfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EVAL = ["test_main", "test_without_limit", "test_controls_2", "test_controls_3", "test_controls_4"]
EPI, FIG1, TV, BLENDER = "episodes_videos", "fig1_frame", "training_videos", ["blender_video", "blender_warehouse"]
TS = re.compile(r"20\d\d-\d\d-\d\d_\d\d-\d\d-\d\d_")                    # rsl_rl run-folder prefix
DATE = re.compile(r"20\d\d-\d\d-\d\d(?:[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?)?")
ABS = re.compile(r"/home/[^/\s\"',]+/[^\s\"',]*?IsaacLab/")
TEXT = (".csv", ".json", ".md", ".txt", ".yaml")
LEAK = re.compile("|".join([r"/home/", r"20\d\d-\d\d-\d\d", re.escape(getpass.getuser()), re.escape(socket.gethostname())]))
SKIP = re.compile(r"(\.log|\.out|\.sh|\.blend\d?|\.lock|\.tmp\w*)$|/\.|/git/|/frames(_amber)?/|/jobs_[^/]*$|/_tb_cache"
                  r"|/(train|test)_jobs\.txt$"                    # job queues of the launchers
                  # early summaries and a preview that no published script makes or reads
                  r"|/test_without_limit/(arena15_analysis\.txt|per_seed_[a-z_]+\.md)$|/fig1_frame/variants_overview\.png$")


def link_names():
    """old (dated) folder name -> neutral name, read from the links in logs/eval and logs/analysis"""
    m = {}
    for base in ("logs/eval", "logs/analysis"):
        for p in glob.glob(os.path.join(ROOT, base, "*")):
            if os.path.islink(p):
                m[os.readlink(p)] = os.path.basename(p)
    return m


OLD2NEW = link_names()


def clean(s: str) -> str:
    s = ABS.sub("", s)
    for o, n in OLD2NEW.items():
        s = s.replace(o, n)
    s = TS.sub("", s)
    s = DATE.sub("", s)
    assert "/home/" not in s, s[:200]
    return s


def put(stage, rel, src, mode):
    """mode: link (unchanged file), text (cleaned text), npz (cleaned strings), pdf (blank creation date)"""
    dst = os.path.join(stage, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if mode == "link":
        os.symlink(os.path.realpath(src), dst)
    elif mode == "text":
        open(dst, "w").write(clean(open(src, errors="surrogateescape").read()))
    elif mode == "pdf":
        b = open(src, "rb").read()
        b = re.sub(rb"/CreationDate \([^)]*\)", lambda m_: b" " * len(m_.group(0)), b)
        open(dst, "wb").write(b)
    elif mode == "npz":
        d = np.load(src, allow_pickle=True)
        out, changed = {}, False
        for k in d.files:
            a = d[k]
            if a.dtype.kind in "US":
                u = a.astype("U")
                a2 = (np.vectorize(clean, otypes=["U"])(u) if u.size else u).astype(a.dtype.kind)
                changed |= not np.array_equal(a, a2)
                a = a2
            elif a.dtype.kind == "O":
                raise ValueError(f"object array {k} in {src}")
            out[k] = a
        if changed:
            np.savez_compressed(dst, **out)
        else:
            os.symlink(os.path.realpath(src), dst)
    return dst


def mode_of(path):
    if path.endswith(TEXT):
        return "text"
    if path.endswith(".pdf"):
        return "pdf"
    return "link"


def files_under(folder):
    for p in sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True)):
        if os.path.isfile(p) and not SKIP.search(p.replace(os.sep, "/")):
            yield p


def stage_eval(stage, lists):
    for name in EVAL:
        src_root = os.path.join(ROOT, "logs", "eval", name)
        for p in files_under(src_root):
            rel = os.path.join("logs", "eval", name, os.path.relpath(p, src_root))
            # classical baselines are not in the paper: their folders (testseed6_baselines/, episodes_baselines/),
            # their per-condition files, the summary that compares them with RL (rebuilt without them by
            # analyse_limiter_retest.py), and the job lists and scheduler state that name their runs
            if ("_baselines/" in rel or "/scheduler/" in rel
                    or os.path.basename(rel) in ("baselines.csv", "limiter_results.txt", "jobs.txt")):
                continue
            rel = TS.sub("", rel)
            if p.endswith(".npz"):
                lists["test_per_episode"].append(put(stage, rel, p, "npz"))
            elif p.endswith(TEXT):
                lists["figure_inputs"].append(put(stage, rel, p, "text"))


def stage_episodes(stage, lists):
    src_root = os.path.join(ROOT, "logs", "analysis", EPI)
    for p in files_under(src_root):
        rel = os.path.join("logs", "analysis", EPI, os.path.relpath(p, src_root))
        if "/raw/" in rel and p.endswith(".npz"):
            lists["figure_inputs"].append(put(stage, rel, p, "npz"))
        elif os.path.basename(p) == "layouts.txt":
            lists["figure_inputs"].append(put(stage, rel, p, "text"))
        elif "/raw/" not in rel:
            lists["episode_maps_videos"].append(put(stage, rel, p, mode_of(p)))
    src_root = os.path.join(ROOT, "logs", "analysis", FIG1)
    for p in files_under(src_root):
        if p.endswith((".png", ".json", ".pdf")):
            rel = os.path.join("logs", "analysis", FIG1, os.path.relpath(p, src_root))
            lists["figure_inputs"].append(put(stage, rel, p, mode_of(p)))
    for b in BLENDER:
        src_root = os.path.join(ROOT, "logs", "analysis", b)
        for p in files_under(src_root):
            rel = os.path.join("logs", "analysis", b, os.path.relpath(p, src_root))
            lists["blender_videos"].append(put(stage, rel, p, "npz" if p.endswith(".npz") else mode_of(p)))


def part_names(logs, e):
    """earlier segments of resumed runs of experiment e: source folder -> published name <run>_part<k>"""
    m, count = {}, {}
    for p in sorted(glob.glob(os.path.join(logs, "_resumed_parts", e, "*"))):  # dated names sort in training order
        base = TS.sub("", os.path.basename(p))
        count[base] = count.get(base, 0) + 1
        m[p] = f"{base}_part{count[base]}"
    return m


def stage_training_videos(stage, lists):
    src_root = os.path.join(ROOT, "logs", "analysis", TV)
    for p in files_under(src_root):
        if p.endswith(".mp4"):
            rel = os.path.join("logs", "analysis", TV, os.path.relpath(p, src_root))
            lists["training_videos"].append(put(stage, rel, p, "link"))
    logs = os.path.join(ROOT, "logs", "rsl_rl")
    for line in open(os.path.join(src_root, "checkpoints.txt")):
        ck = line.split()[-1].split("/")                    # logs/rsl_rl/<exp>/<run>/model_<k>.pt
        if ck[-1] == "model_1499.pt":                        # already in trained_policies.zip
            continue
        src = os.path.join(ROOT, *ck)
        if ck[2] == "_resumed_parts":
            name = part_names(logs, ck[3])[os.path.join(logs, "_resumed_parts", ck[3], ck[4])]
            rel = os.path.join("logs", "rsl_rl", "_resumed_parts", ck[3], name, ck[5])
        else:
            rel = os.path.join("logs", "rsl_rl", ck[2], TS.sub("", ck[3]), ck[4])
        lists["training_videos"].append(put(stage, rel, src, "link"))


def stage_runs(stage, lists):
    logs = os.path.join(ROOT, "logs", "rsl_rl")
    exps = sorted(e for e in os.listdir(logs) if e.startswith("sar_arena12") and "randbat" not in e)
    n = 0

    def run(src, rel_dir, with_policy):
        evs = sorted(glob.glob(os.path.join(src, "events.out.tfevents.*")))
        for k, ev in enumerate(evs):
            lists["training_logs"].append(put(stage, os.path.join(rel_dir, f"events.out.tfevents.{k:02d}"), ev, "link"))
        for y in sorted(glob.glob(os.path.join(src, "params", "*.yaml"))):
            r = os.path.join(rel_dir, "params", os.path.basename(y))
            lists["training_logs"].append(put(stage, r, y, "text"))
            if with_policy:
                lists["trained_policies"].append(r)
        if with_policy:
            lists["trained_policies"].append(put(stage, os.path.join(rel_dir, "model_1499.pt"),
                                                 os.path.join(src, "model_1499.pt"), "link"))

    for e in exps:
        for d in sorted(glob.glob(os.path.join(logs, e, "*_s[0-9]"))):
            if not os.path.exists(os.path.join(d, "model_1499.pt")):
                continue
            run(d, os.path.join("logs", "rsl_rl", e, TS.sub("", os.path.basename(d))), True)
            n += 1
        for p, name in part_names(logs, e).items():
            run(p, os.path.join("logs", "rsl_rl", "_resumed_parts", e, name), False)
    return n


STORED = (".mp4", ".gif", ".png", ".jpg", ".pt", ".npz", ".pdf")   # already compressed


def write_zip(z, stage, rels):
    """zip with a fixed entry time (1980-01-01, the earliest the format allows), so no file date is published"""
    with zipfile.ZipFile(z, "w", allowZip64=True) as zf:
        for rel in rels:
            zi = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            zi.external_attr = 0o644 << 16
            zi.compress_type = zipfile.ZIP_STORED if rel.endswith(STORED) else zipfile.ZIP_DEFLATED
            with open(os.path.join(stage, rel), "rb") as src, zf.open(zi, "w", force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, 1 << 24)


def main():
    out = os.path.abspath(sys.argv[1])
    names = ["figure_inputs", "training_logs", "trained_policies", "test_per_episode", "episode_maps_videos",
             "blender_videos", "training_videos"]
    build = sys.argv[2:] or names                            # archives to (re)build, the others are kept
    assert set(build) <= set(names), f"unknown archive in {build}"
    os.makedirs(out, exist_ok=True)
    stage = os.path.join(out, ".stage")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    lists = {k: [] for k in names}
    n = None
    if {"figure_inputs", "test_per_episode"} & set(build):
        stage_eval(stage, lists)
    if {"figure_inputs", "episode_maps_videos", "blender_videos"} & set(build):
        stage_episodes(stage, lists)
    if {"training_logs", "trained_policies"} & set(build):
        n = stage_runs(stage, lists)
    if "training_videos" in build:
        stage_training_videos(stage, lists)
    # nothing machine-specific may remain in the staged text files
    bad = []
    for k in names:
        for p in lists[k]:
            p = p if os.path.isabs(p) else os.path.join(stage, p)
            if p.endswith(TEXT) and LEAK.search(open(p, errors="ignore").read()):
                bad.append(p)
    if bad:
        raise SystemExit(f"{len(bad)} staged text files still contain paths or dates, e.g. {bad[:3]}")
    old = {}
    if os.path.exists(os.path.join(out, "SIZES.txt")):
        old = {l.split()[0]: l.rstrip("\n") for l in open(os.path.join(out, "SIZES.txt")) if l.strip()}
    sizes = {}
    for k in build:
        rels = sorted({os.path.relpath(p if os.path.isabs(p) else os.path.join(stage, p), stage) for p in lists[k]})
        z = os.path.join(out, f"{k}.zip")
        if os.path.exists(z):
            os.remove(z)
        write_zip(z, stage, rels)
        sizes[k] = f"{k + '.zip':24s} {len(rels):6d} files  {os.path.getsize(z) / 2**20:8.0f} MiB"
        print(sizes[k], flush=True)
    lines = [sizes.get(k) or old.get(f"{k}.zip") for k in names if os.path.exists(os.path.join(out, f"{k}.zip"))]
    if n is not None:
        lines.append(f"policies: {sum(1 for p in lists['trained_policies'] if p.endswith('model_1499.pt'))} "
                     f"(expected 215), runs {n}")
    elif "policies:" in old:
        lines.append(old["policies:"])
    open(os.path.join(out, "SIZES.txt"), "w").write("\n".join(lines) + "\n")
    old = {}
    if os.path.exists(os.path.join(out, "SHA256SUMS.txt")):
        old = {l.split()[1]: l.rstrip("\n") for l in open(os.path.join(out, "SHA256SUMS.txt")) if l.strip()}
    with open(os.path.join(out, "SHA256SUMS.txt"), "w") as f:
        for k in names:
            z = os.path.join(out, f"{k}.zip")
            if not os.path.exists(z):
                continue
            if k not in build and f"{k}.zip" in old:
                f.write(old[f"{k}.zip"] + "\n")
                continue
            h = hashlib.sha256()
            with open(z, "rb") as zf:
                for chunk in iter(lambda: zf.read(1 << 24), b""):
                    h.update(chunk)
            f.write(f"{h.hexdigest()}  {k}.zip\n")
    shutil.rmtree(stage)
    print(lines[-1])


if __name__ == "__main__":
    main()
