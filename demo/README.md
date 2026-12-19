# Demo web app

An interactive view of the whole pipeline: pick any image from CUB-200-2011 (train, validation or
test) and follow it through every step of classification, colorization and captioning, with the
intermediate results computed live by the project's own code in `src/`.

| Page | What it shows |
|---|---|
| **Pipeline** | The image through all three tasks at once |
| **Data** | Dataset facts from the EDA, the raw record with its 10 captions, light/strong augmentation samples |
| **Classification** | Resize/crop, normalized channels, feature maps of every encoder stage, pooled vector, top-5 of all three models, Grad-CAM |
| **Colorization** | RGB → Lab (L, a, b), encoder feature shapes, predicted a/b, output vs ground truth, error map, PSNR/SSIM/MAE |
| **Captioning** | Caption cleaning and token ids, the 7×7 encoder memory, word-by-word greedy decoding with next-word probabilities and attention, beam search step by step, final scores, all six models compared |
| **Results** | Saved test results of every task, grid vs random search, benchmarks |

## Run it

**1. Python side** (from the repository root, in the project's virtual environment):

```bash
pip install -r requirements.txt fastapi "uvicorn[standard]"
python -m src.cli prepare-data          # once: downloads the dataset to data/cub/
```

Put the checkpoints listed in [`models.json`](models.json) in a folder (default `demo_models/` in the
repository root). The colorization checkpoints are already in `checkpoints/colorization/`.
Models that are missing are simply hidden in the UI.

**2. Build the interface once** (Node.js 20+):

```bash
cd demo/web
npm install
npm run build
```

**3. Start the app:**

```bash
python -m demo.server --models-dir demo_models
```

Open http://127.0.0.1:8000. Add `--data-dir <folder>` if the dataset is not in the default place.

**While editing the interface**, run the API and the Vite dev server side by side
(`npm run dev` in `demo/web`, then open http://localhost:5173); `/api` requests are forwarded to port 8000.

## How it works

- `server.py`: FastAPI routes (`/api/classify/...`, `/api/colorize/...`, `/api/caption/...`, ...).
- `pipeline.py`: loads each checkpoint with the task's own loader (`ClassificationTask._load`, ...)
  and runs the same transforms, models, Grad-CAM, Lab conversion and metrics as the command line tool.
  It only adds recording of intermediate results. The beam-search trace follows the same rules as
  `CaptionModel._beam`, and the page shows a warning if the two ever disagree.
- `web/`: React + TypeScript (Vite). Images arrive as PNG data URLs inside the JSON responses.

Everything runs on a CPU; the first request for each task loads its models (a few seconds).

## Static version (GitHub Pages)

GitHub Pages cannot run the Python models, so the online version shows **precomputed** results for a
few chosen birds (`IMAGES` in [`export_static.py`](export_static.py)):

```bash
python -m demo.export_static --models-dir demo_models     # writes demo/web/public/static-data/
cd demo/web
VITE_STATIC=1 npm run build                               # the app reads those files instead of /api
```

On every push to `main` that changes `demo/web/`, the workflow
[`.github/workflows/pages.yml`](../.github/workflows/pages.yml) builds the static app and publishes it.
One-time setup: repository **Settings → Pages → Source: GitHub Actions**.
