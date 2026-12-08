"""Text overlay + H.264 encoding for the Blender flight replay (blender_flight_video.py).

Reads <dir>/frames/####.png and the flight npz; writes <dir>/flight_blender.mp4 (with a light overlay: title during
the intro, time, victims confirmed, sensor dropout, a small legend, closing line) and <dir>/flight_blender_clean.mp4
(no text, for slides). Frame timing must match blender_flight_video.py (30 fps, 3.0 s intro, 4.5 s outro).

    python scripts/uav_research/compose_flight_video.py <dir> <flight npz> [--label "GRU, dual-clip + λ schedule"]
"""

import argparse
import glob
import os
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("flight")
ap.add_argument("--label", default="GRU policy, dual-clip PPO + GAE-λ schedule")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--intro", type=float, default=3.0)
ap.add_argument("--prefix", default="flight_blender", help="output name: <prefix>.mp4 and <prefix>_clean.mp4")
ap.add_argument("--beam", action="store_true", help="legend: camera footprint drawn as a light beam (warehouse look)")
args = ap.parse_args()

D = np.load(args.flight, allow_pickle=True)
DT, FOUND, DROP = float(D["step_dt"]), D["found"], D["dropout"]
NS, NV = len(FOUND), FOUND.shape[1]
COND, AREA, NOBS = str(D["condition"]), float(D["area"]), len(D["pillars"])
LAYOUT = int(D["layout"]) if "layout" in D else None
T_END = (NS - 1) * DT
F_INTRO = int(args.intro * args.fps)
frames = sorted(glob.glob(os.path.join(args.dir, "frames", "*.png")))
assert frames and all(os.path.getsize(f) > 0 for f in frames), "missing or empty frames"
W, H = Image.open(frames[0]).size
S = W / 1920  # layout designed at 1920 x 1080

LATO = "/usr/share/fonts/truetype/lato/Lato-{}.ttf"


def font(w, px):
    return ImageFont.truetype(LATO.format(w), int(px * S))


F_T1, F_T2 = font("Bold", 34), font("Regular", 23)
F_TIME, F_SMALL, F_LEG = font("Bold", 40), font("Semibold", 22), font("Regular", 19)
F_BIG, F_SUB = font("Black", 64), font("Regular", 30)
RED, GREEN, YELLOW, BLUE, CYAN = (255, 70, 55), (60, 235, 110), (255, 210, 70), (120, 185, 255), (60, 170, 255)
WHITE, GREY = (255, 255, 255), (205, 210, 218)

# static top shade
shade = Image.new("L", (W, H), 0)
sd = ImageDraw.Draw(shade)
for y in range(int(170 * S)):
    sd.line([(0, y), (W, y)], fill=int(150 * (1 - y / (170 * S)) ** 1.6))
for y in range(int(130 * S)):
    yy = H - 1 - y
    sd.line([(0, yy), (W, yy)], fill=int(110 * (1 - y / (130 * S)) ** 1.6))


def text(d, xy, s, f, fill, anchor="la", alpha=1.0):
    d.text(xy, s, font=f, fill=(*fill, int(255 * alpha)), anchor=anchor)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def overlay(img, f):
    t = float(np.clip((f - 1 - F_INTRO) / args.fps, 0.0, T_END))
    s_ = int(np.clip(round(t / DT), 0, NS - 1))
    in_flight = F_INTRO < f <= F_INTRO + int(round(T_END * args.fps))
    after = f > F_INTRO + int(round(T_END * args.fps))
    hud = ease((f - F_INTRO + 15) / 20)  # HUD fades in at take-off
    base = img.convert("RGBA")
    dark = Image.new("RGBA", (W, H), (8, 10, 14, 0))
    dark.putalpha(shade.point(lambda v: int(v * max(hud, 0.0))))
    base = Image.alpha_composite(base, dark)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    m = 44 * S
    # intro title
    a_int = ease((f - 8) / 18) * (1 - ease((f - (F_INTRO - 12)) / 16))
    if a_int > 0:
        band = Image.new("L", (W, H), 0)
        bd = ImageDraw.Draw(band)
        yc, hb = H * 0.40 + 28 * S, 150 * S
        for y in range(int(yc - hb), int(yc + hb)):
            bd.line([(0, y), (W, y)], fill=int(165 * a_int * (1 - abs(y - yc) / hb) ** 1.3))
        dk = Image.new("RGBA", (W, H), (6, 8, 12, 0))
        dk.putalpha(band)
        lay = Image.alpha_composite(lay, dk)
        d = ImageDraw.Draw(lay)
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        text(gd, (W / 2, H * 0.40), "Search and rescue with a memory policy", F_BIG, (0, 0, 0), "mm", 0.8 * a_int)
        lay = Image.alpha_composite(lay, glow.filter(ImageFilter.GaussianBlur(10 * S)))
        d = ImageDraw.Draw(lay)
        text(d, (W / 2, H * 0.40), "Search and rescue with a memory policy", F_BIG, WHITE, "mm", a_int)
        text(d, (W / 2, H * 0.40 + 62 * S), f"Crazyflie in Isaac Lab · {AREA:.0f} m arena · {NV} victims · "
             f"{NOBS} obstacles · intermittent GPS", F_SUB, GREY, "mm", a_int)
    if hud > 0:
        text(d, (m, m), args.label, F_T1, WHITE, alpha=hud)
        lay_s = f" (layout {LAYOUT})" if LAYOUT is not None else ""
        text(d, (m, m + 44 * S), f"Isaac Lab test {COND}{lay_s} · real-time replay in Blender (Cycles)", F_T2, GREY,
             alpha=hud)
        # time and confirmed victims (top right)
        text(d, (W - m, m - 4 * S), f"{t:4.1f} s", F_TIME, WHITE, "ra", hud)
        nf = int(FOUND[s_].sum()) if not after else int(FOUND[-1].sum())
        r, gap = 9 * S, 27 * S
        x0 = W - m - (NV - 1) * gap - r
        yd = m + 70 * S
        for k in range(NV):
            ok = (FOUND[s_, k] if not after else FOUND[-1, k])
            cx = x0 + k * gap
            if ok:
                d.ellipse([cx - r, yd - r, cx + r, yd + r], fill=(*GREEN, int(255 * hud)))
            else:
                d.ellipse([cx - r, yd - r, cx + r, yd + r], outline=(*RED, int(255 * hud)), width=max(2, int(3 * S)))
        text(d, (W - m, yd + 22 * S), f"{nf} / {NV} victims confirmed", F_SMALL, GREY, "ra", hud)
        if in_flight and DROP[s_]:
            text(d, (W - m, yd + 52 * S), "camera dropout", F_SMALL, (255, 170, 90), "ra", hud)
        # legend (bottom left)
        items = [("ring", RED, "victim, not yet confirmed"), ("ring", GREEN, "confirmed"),
                 ("ring", YELLOW, "GPS position fix"),
                 ("disc", BLUE, "camera footprint (light cone)" if args.beam else "camera footprint"),
                 ("line", CYAN, "flight path")]
        x, y = m, H - m - 6 * S
        for kind, col, lab in items:
            al = int(255 * hud * 0.95)
            if kind == "ring":
                d.ellipse([x, y - 16 * S, x + 16 * S, y], outline=(*col, al), width=max(2, int(3 * S)))
            elif kind == "disc":
                d.ellipse([x, y - 16 * S, x + 16 * S, y], fill=(*col, int(al * 0.55)), outline=(*col, al),
                          width=max(1, int(2 * S)))
            else:
                d.line([x, y - 8 * S, x + 18 * S, y - 8 * S], fill=(*col, al), width=max(2, int(4 * S)))
            text(d, (x + 24 * S, y - 8 * S), lab, F_LEG, GREY, "lm", hud * 0.95)
            x += 24 * S + d.textlength(lab, font=F_LEG) + 30 * S
    if after:
        a = ease((f - F_INTRO - int(round(T_END * args.fps)) - 20) / 20)
        nf = int(FOUND[-1].sum())
        msg = f"All {NV} victims confirmed in {T_END:.1f} s" if nf == NV else f"{nf} of {NV} victims confirmed"
        glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        text(ImageDraw.Draw(glow), (W / 2, H - 120 * S), msg, F_BIG, (0, 0, 0), "mm", 0.8 * a)
        lay = Image.alpha_composite(lay, glow.filter(ImageFilter.GaussianBlur(10 * S)))
        text(ImageDraw.Draw(lay), (W / 2, H - 120 * S), msg, F_BIG, WHITE, "mm", a)
    return Image.alpha_composite(base, lay).convert("RGB")


ff = imageio_ffmpeg.get_ffmpeg_exe()


def encoder(path):
    return subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path], stdin=subprocess.PIPE)


hud_p, clean_p = encoder(os.path.join(args.dir, f"{args.prefix}.mp4")), encoder(
    os.path.join(args.dir, f"{args.prefix}_clean.mp4"))
for path in frames:
    f = int(os.path.splitext(os.path.basename(path))[0])
    im = Image.open(path).convert("RGB")
    clean_p.stdin.write(im.tobytes())
    hud_p.stdin.write(overlay(im, f).tobytes())
    if f in (60, F_INTRO + 300, len(frames)):
        overlay(im, f).save(os.path.join(args.dir, f"preview_{f:04d}.png"))
for p_ in (hud_p, clean_p):
    p_.stdin.close()
    p_.wait()
print(f"[compose] {len(frames)} frames -> {args.prefix}.mp4, {args.prefix}_clean.mp4 in {args.dir}")
