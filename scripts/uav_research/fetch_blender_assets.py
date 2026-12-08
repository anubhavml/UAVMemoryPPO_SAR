"""Downloads the CC0 Poly Haven assets of blender_warehouse_video.py (textures 2k jpg, models glTF 1k, one HDRI, about
184 MB) through the Poly Haven API, with the md5 checksums the API lists. Files already present and intact are skipped.

    python scripts/uav_research/fetch_blender_assets.py [folder]     (default ~/blender/assets/polyhaven)

blender_warehouse_video.py also needs the Human Base Meshes bundle v1.4.1 of Blender Studio (CC0, file bundle.zip,
50,643,039 bytes, sha256 811f43accbb31a88266d932f8f5563b2d13586fca0ba2693aad1f5fe582b3515), available from the asset
demo files on blender.org. Unzip it in ~/blender/assets/human_base_meshes/ (or pass --humans to the render script).
"""
import hashlib, json, os, sys, urllib.request
ROOT = os.path.abspath(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/blender/assets/polyhaven"))
UA = {"User-Agent": "uav-sar-render/1.0"}
TEX = ["concrete_floor_worn_001", "rubble", "dirty_concrete", "rough_concrete", "concrete_wall_006",
       "rusty_corrugated_iron", "rusty_metal_02", "factory_brick", "concrete_debris", "dirty_carpet"]
MOD = ["concrete_road_barrier", "Barrel_01", "barrel_03", "cardboard_box_01", "wooden_crate_02",
       "steel_frame_shelves_01", "worn_metal_rack", "old_tyre", "cement_bag", "ladder_sectioned_01",
       "plastic_crate_03", "portable_searchlight", "metal_trash_can", "namaqualand_stones_01", "rock_07",
       "metal_jerrycan", "propane_tank", "portable_generator", "mounted_fluorescent_lights", "hand_truck",
       "wooden_military_crate", "trashbag"]
HDRI = ["kloofendal_48d_partly_cloudy_puresky"]
MAPS = ["Diffuse", "nor_gl", "Rough", "Displacement", "AO"]

def get_json(u):
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60))

def fetch(url, md5, dst):
    if os.path.exists(dst) and hashlib.md5(open(dst, "rb").read()).hexdigest() == md5:
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()
    assert hashlib.md5(data).hexdigest() == md5, f"md5 mismatch {url}"
    open(dst, "wb").write(data)
    return len(data)

tot = 0
for a in TEX:
    f = get_json(f"https://api.polyhaven.com/files/{a}")
    for m in MAPS:
        if m in f and "2k" in f[m]:
            e = f[m]["2k"]["jpg"] if "jpg" in f[m]["2k"] else f[m]["2k"]["png"]
            tot += fetch(e["url"], e["md5"], os.path.join(ROOT, "textures", a, os.path.basename(e["url"])))
    print("tex", a, flush=True)
for a in MOD:
    f = get_json(f"https://api.polyhaven.com/files/{a}")
    g = f["gltf"]["1k"]["gltf"]
    d = os.path.join(ROOT, "models", a)
    tot += fetch(g["url"], g["md5"], os.path.join(d, os.path.basename(g["url"])))
    for rel, e in g.get("include", {}).items():
        tot += fetch(e["url"], e["md5"], os.path.join(d, rel))
    print("model", a, flush=True)
for a in HDRI:
    f = get_json(f"https://api.polyhaven.com/files/{a}")
    e = f["hdri"]["4k"]["hdr"]
    tot += fetch(e["url"], e["md5"], os.path.join(ROOT, "hdri", os.path.basename(e["url"])))
    print("hdri", a, flush=True)
print(f"downloaded {tot/1e6:.0f} MB")
