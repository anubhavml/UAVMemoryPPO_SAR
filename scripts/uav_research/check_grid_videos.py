"""Check (and if needed rebuild) the 2 x 8 grid videos written by record_video.py, without Isaac Sim.

A grid is broken when it has fewer frames than the longest single-policy video of its condition (e.g. the process was
killed while assembling it). Broken or missing grids are rebuilt with ffmpeg's xstack filter (low memory, separate
process), from the 16 single videos in the fixed panel order (top: PPO, bottom: dual-clip + lambda-sched.).

    python scripts/uav_research/check_grid_videos.py <episodes_videos folder> [--fix]
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys

import imageio.v2 as imageio
import imageio_ffmpeg

# 16 panels (2 x 8), the memoryless controls B and C next to the MLP; panels 480 x 270
NETS = ["MLP", "MLP_wide_B", "MLP_position_C", "GRU", "LSTM", "GTrXL", "xLSTM", "Mamba"]
ORDER = [f"{n}_PPO" for n in NETS] + [f"{n}_dual_clip_lambda_sched" for n in NETS]
PW, PH = 480, 270


def frames(path):
    try:
        return imageio.get_reader(path).count_frames()
    except Exception:  # noqa: BLE001
        return -1


def rebuild(vdir):
    files = [os.path.join(vdir, f"{k}.mp4") for k in ORDER]
    n = len(files)
    cols = n // 2
    longest = max(frames(f) for f in files)
    inputs, scaled = [], []
    for i, f in enumerate(files):
        inputs += ["-i", f]
        # hold the last frame so every panel lasts as long as the longest video
        scaled.append(f"[{i}:v]scale={PW}:{PH},tpad=stop_mode=clone:stop=-1[v{i}]")
    layout = "|".join(f"{(i % cols) * PW}_{(i // cols) * PH}" for i in range(n))
    filt = ";".join(scaled) + ";" + "".join(f"[v{i}]" for i in range(n)) + f"xstack=inputs={n}:layout={layout}[out]"
    out = os.path.join(vdir, "grid.mp4")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *inputs, "-filter_complex", filt, "-map",
           "[out]", "-frames:v", str(longest), "-r", "20", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out]
    subprocess.run(cmd, check=True)
    return frames(out), longest


def main(folder, fix):
    bad = 0
    for vdir in sorted(glob.glob(os.path.join(folder, "*", "video"))):
        cond = os.path.basename(os.path.dirname(vdir))
        singles = [os.path.join(vdir, f"{k}.mp4") for k in ORDER]
        missing = [os.path.basename(f) for f in singles if not os.path.exists(f) or frames(f) <= 0]
        if missing:
            print(f"{cond:12s} MISSING single videos: {missing}")
            bad += 1
            continue
        longest = max(frames(f) for f in singles)
        g = frames(os.path.join(vdir, "grid.mp4"))
        try:
            gw = imageio.get_reader(os.path.join(vdir, "grid.mp4")).get_meta_data()["size"][0]
        except Exception:  # noqa: BLE001
            gw = -1
        ok = g >= longest and gw == PW * len(ORDER) // 2  # an older 12-panel grid is outdated
        print(f"{cond:12s} grid {g:5d} / longest single {longest:5d}  {'ok' if ok else 'BROKEN'}")
        if not ok:
            bad += 1
            if fix:
                print(f"  rebuilt: {rebuild(vdir)}")
    print(f"{bad} condition(s) with problems" + (" (fixed where possible)" if fix else ""))


if __name__ == "__main__":
    main(sys.argv[1], "--fix" in sys.argv)
