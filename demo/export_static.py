"""Precompute the demo for a few images, so it can be hosted as a static site (GitHub Pages).

    python -m demo.export_static --models-dir demo_models

Runs every model once on the images in ``IMAGES`` and saves exactly the JSON the API would return,
plus the photos, under ``demo/web/public/static-data/``. The React app built with
``VITE_STATIC=1`` reads these files instead of calling ``demo/server.py``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# (split, file name): correct and wrong predictions, the report's Grad-CAM and attention examples
IMAGES = [
    ("test", "Black_Footed_Albatross_0001_796111.jpg"),
    ("test", "Yellow_Headed_Blackbird_0035_8447.jpg"),
    ("test", "Least_Auklet_0041_795107.jpg"),
    ("test", "Indigo_Bunting_0063_11820.jpg"),
    ("test", "American_Crow_0004_25819.jpg"),
    ("test", "Western_Meadowlark_0108_78155.jpg"),
    ("val", "American_Goldfinch_0014_32154.jpg"),
    ("val", "Acadian_Flycatcher_0054_29113.jpg"),
    ("val", "American_Pipit_0002_100023.jpg"),
    ("val", "American_Redstart_0013_103677.jpg"),
    ("val", "Baltimore_Oriole_0133_87602.jpg"),
    ("val", "Cardinal_0052_18334.jpg"),
    ("val", "Painted_Bunting_0055_15208.jpg"),
    ("val", "Vermilion_Flycatcher_0006_42564.jpg"),
]
OUT = ROOT / "demo" / "web" / "public" / "static-data"


def write(path: Path, data) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
    return len(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models-dir", help="folder with the checkpoints listed in demo/models.json")
    parser.add_argument("--data-dir", help="folder with cub/train and cub/test")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.models_dir:
        os.environ["MBV_MODELS_DIR"] = str(Path(args.models_dir).resolve())
    if args.data_dir:
        os.environ["MBV_DATA_DIR"] = str(Path(args.data_dir).resolve())
    os.environ["MBV_IMAGE_FORMAT"] = "JPEG"          # much smaller than PNG

    from demo import pipeline as P                    # after the environment is set

    d = P.data()
    index = {(s, m["file_name"]): m for s in ("train", "val", "test") for m in d.meta[s]}
    items = [index[key] for key in IMAGES]
    if args.out.exists():
        shutil.rmtree(args.out)
    sizes: dict[str, int] = {}

    def save(rel: str, data) -> None:
        sizes[rel.split("/")[0]] = sizes.get(rel.split("/")[0], 0) + write(args.out / rel, data)

    models = {task: P.available(task) for task in ("classification", "colorization", "captioning")}
    save("meta.json", {"static": True, "species": [{"id": i, "name": n} for i, n in enumerate(d.class_names)],
                       "splits": {s: sum(1 for m in items if m["split"] == s) for s in ("train", "val", "test")},
                       "models": models, "items": items})
    save("results.json", P.results())

    for m in items:
        t0 = time.time()
        s, i = m["split"], m["index"]
        key = f"{s}_{i}"
        rec = d.record(s, i)
        for size, name in ((None, f"img/{key}.jpg"), (180, f"img/{key}_thumb.jpg")):
            image = rec["image"].copy()
            if size:
                image.thumbnail((size, size))
            else:
                image.thumbnail((500, 500))
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=85)
            (args.out / name).parent.mkdir(parents=True, exist_ok=True)
            (args.out / name).write_bytes(buffer.getvalue())
            sizes["img"] = sizes.get("img", 0) + len(buffer.getvalue())
        save(f"sample/{key}.json", {**P.public(rec), "captions": P.split_description(rec["description"])})
        save(f"augment/{key}.json", P.augment(s, i))
        save(f"classify/{key}.json", P.classify(s, i))
        save(f"colorize/{key}.json", P.colorize(s, i))
        for model in models["captioning"]:
            save(f"caption/{key}_{model}.json", P.caption(s, i, model))
        save(f"caption-compare/{key}.json", P.caption_compare(s, i))
        print(f"[export] {m['file_name']} ({s}) in {time.time() - t0:.0f} s", flush=True)

    total = sum(sizes.values())
    print("[export] sizes (MB):", {k: round(v / 1e6, 1) for k, v in sizes.items()}, "total", round(total / 1e6, 1))


if __name__ == "__main__":
    main()
