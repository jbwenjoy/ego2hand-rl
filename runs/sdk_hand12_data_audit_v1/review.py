"""Render the raw egocentric evidence for the nine preselected windows."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from PIL import Image, ImageDraw

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0, str(root / "runs/hocap_supplementary_reservation_v1"))
import fetch

fetch.DATA = out / "source"
fetch.configure()
probes = {(r["object"], r["sequence"]): r["bounds"] for r in
          json.loads((out / "source_motion.json").read_bytes())}


def panel(row):
    seq, obj, w = row["sequence"], row["object"], row["window"]
    b = probes[obj, seq]
    frames = [w["first"], b["lift_frame"], (b["lift_frame"] + b["placement_frame"]) // 2,
              b["placement_frame"], w["last"]]
    paths = fetch.get(seq.split("/")[0], [f"{seq}/hololens_kv5h72/color_{i:06}.jpg" for i in frames])
    strip = Image.new("RGB", (1000, 132))
    ImageDraw.Draw(strip).text((3, 1), f"{seq}    {obj}    {frames}", fill="white")
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            strip.paste(im.resize((200,112)), (i*200,20))
    return strip


rows = json.loads((out / "windows.json").read_bytes())
canvas = Image.new("RGB", (1000, 132 * len(rows)))
with ThreadPoolExecutor(3) as pool:
    for i, strip in enumerate(pool.map(panel, rows)):
        canvas.paste(strip, (0, i*132))
canvas.save(out / "source_review.jpg", quality=91)
