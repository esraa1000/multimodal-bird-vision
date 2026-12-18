"""Demo web app: a FastAPI backend for the React UI in ``demo/web``.

    python -m demo.server                     # http://127.0.0.1:8000 (serves demo/web/dist if built)
    python -m demo.server --port 8000 --reload

Checkpoints are listed in ``demo/models.json``; set ``MBV_MODELS_DIR`` to the folder holding them.
The dataset is the one ``python -m src.cli prepare-data`` downloads (or set ``MBV_DATA_DIR``).
"""

from __future__ import annotations

import argparse
import io
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import FileResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from demo import pipeline  # noqa: E402

app = FastAPI(title="Multimodal Bird Vision demo")
SPLITS = ("train", "val", "test")


def check(split: str, index: int) -> None:
    if split not in SPLITS:
        raise HTTPException(404, f"split must be one of {SPLITS}")
    if not 0 <= index < len(pipeline.data().items[split]):
        raise HTTPException(404, f"index out of range for {split}")


@app.get("/api/meta")
def meta():
    d = pipeline.data()
    return {"species": [{"id": i, "name": n} for i, n in enumerate(d.class_names)],
            "splits": {s: len(d.items[s]) for s in SPLITS},
            "models": {task: pipeline.available(task) for task in ("classification", "colorization", "captioning")}}


@app.get("/api/images")
def images(split: str = "test", species: int | None = None, q: str = "", offset: int = 0,
           limit: int = Query(48, le=200)):
    if split not in SPLITS:
        raise HTTPException(404, "unknown split")
    return pipeline.data().search(split, species, q, offset, limit)


@lru_cache(maxsize=4096)
def _jpeg(split: str, index: int, size: int | None) -> bytes:
    image = pipeline.data().record(split, index)["image"]
    if size:
        image.thumbnail((size, size))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


@app.get("/api/image/{split}/{index}")
def image(split: str, index: int, size: int | None = None):
    check(split, index)
    return Response(_jpeg(split, index, size), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=86400"})


@app.get("/api/sample/{split}/{index}")
def sample(split: str, index: int):
    check(split, index)
    rec = pipeline.data().record(split, index)
    raw = pipeline.split_description(rec["description"])
    return {**pipeline.public(rec), "captions": raw}


@app.get("/api/augment/{split}/{index}")
def augment(split: str, index: int):
    check(split, index)
    return pipeline.augment(split, index)


@app.get("/api/classify/{split}/{index}")
def classify(split: str, index: int):
    check(split, index)
    return pipeline.classify(split, index)


@app.get("/api/colorize/{split}/{index}")
def colorize(split: str, index: int):
    check(split, index)
    return pipeline.colorize(split, index)


@app.get("/api/caption/{split}/{index}")
def caption(split: str, index: int, model: str = "effnet_lstm_attention"):
    check(split, index)
    if model not in pipeline.available("captioning"):
        raise HTTPException(404, f"caption model {model} is not available")
    return pipeline.caption(split, index, model)


@app.get("/api/caption-compare/{split}/{index}")
def caption_compare(split: str, index: int):
    check(split, index)
    return pipeline.caption_compare(split, index)


@app.get("/api/results")
def results():
    return pipeline.results()


DIST = Path(__file__).parent / "web" / "dist"
if DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        file = DIST / path
        return FileResponse(file if path and file.is_file() else DIST / "index.html")


def main() -> None:
    import uvicorn
    parser = argparse.ArgumentParser(description="Run the demo web app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument("--data-dir", help="folder with cub/train and cub/test (default: paths in configs/base.yaml)")
    parser.add_argument("--models-dir", help="folder with the checkpoints listed in demo/models.json")
    args = parser.parse_args()
    import os
    if args.data_dir:
        os.environ["MBV_DATA_DIR"] = str(Path(args.data_dir).resolve())
    if args.models_dir:
        os.environ["MBV_MODELS_DIR"] = str(Path(args.models_dir).resolve())
    uvicorn.run("demo.server:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
