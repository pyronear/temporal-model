# 🕐🔥 temporal-model

Monolithic repository for the Pyronear **temporal smoke classifier**:
train it, evaluate it, and serve it behind an API.

The model is a per-tube smoke classifier: a YOLO detector proposes boxes, boxes
are linked into temporal tubes (greedy IoU), each tube's frames are cropped to
224×224 patches and scored by a **ViT (DINOv2) backbone + transformer head**
that emits one logit per tube.

**[How the model works →](docs/README.md)** — illustrated step-by-step guide
through the full pipeline, with figures generated from real sequences.

## Packages

Seven independent packages, each with its own `pyproject.toml` and `tests/`.

| Path | Import | Purpose |
|------|--------|---------|
| `core/`  | `temporal_model.core`  | Model, tube building, patch extraction, inference, packaging. |
| `train/` | `temporal_model.train` | DVC training pipeline. Depends on `core`. |
| `eval/`  | `temporal_model.eval`  | DVC evaluation pipeline (packaged-model protocol metrics). Depends on `core`. |
| `api/`   | `temporal_model.api`   | FastAPI serving layer, shipped as a Docker service. Depends on `core`. |
| `benchmark/` | `temporal_model.benchmark` | Latency/throughput/resource benchmark with a per-stage `predict()` breakdown, runnable across VMs. Depends on `core`. |
| `monitor/` | `temporal_model.monitor` | Production decision replay: import scored sequences from alert-api, re-run them through the pinned api+model release, view tubes in the eval viewer. |
| `triage/` | `temporal_model.triage` | Annotation-backlog triage: pull the pyro-annotator unannotated queue (read-only), score it, split into an unlabel worklist + a local-review viewer set. Depends on `core`. |

`train`/`eval`/`api`/`benchmark` depend on `core` via a `uv` path source
(`temporal-model-core = { path = "../core", editable = true }`). `core` and
`train` pull in PyTorch / timm / ultralytics, so their first `uv sync` is large.

## Quick start

```bash
make                # list all available targets (same as `make help`)
make install        # uv sync across all seven packages
make test           # pytest across all seven packages
make lint           # ruff check across all seven packages + docs/assets/scripts
```

Per package, `cd <pkg> && make install|lint|format|test`.

### Run the API locally (Docker)

```bash
make fetch-model   # download the released model.zip from HuggingFace (no creds)
make serve         # API + MinIO via docker compose, http://localhost:8000 (GET /health)
```

`make export-onnx` derives the torch-free `api/models/model_onnx.zip` from
that `model.zip` (`make fetch-model-onnx` downloads the released one). See
`core/README.md` for the `[torch]` / `[onnx]` extras.

`serve` is equivalent to `cd api && docker compose up --build` and refuses to
start until `api/models/model.zip` exists, so run `make fetch-model` first (it
pulls v0.1.0 from the public HuggingFace repo; override with
`make fetch-model MODEL_VERSION=x.y.z`). The compose stack ships local-dev MinIO
defaults (bucket `frames`, `minioadmin` creds); with the model present
`/health` reports `model_loaded: true`.

### Benchmark the model

```bash
make fetch-model                                  # ensure api/models/model.zip exists
cd benchmark && make install && dvc pull          # deps + pyro-annotator store
uv run temporal-benchmark core --model ../api/models/model.zip
```

Times each stage of `predict()` (yolo / tubes / crop+IO / vit / trigger) over
the pyro-annotator sequence store and writes a self-describing report under
`benchmark/data/08_reporting/<host>-<timestamp>/`. Designed to run on different
VMs for comparison — see `benchmark/README.md` and the `scripts/` provision /
push / pull helpers.

### Triage the annotation backlog

```bash
cd triage && make install                          # uv sync (brings dvc[s3])
AWS_PROFILE=pyronear uv run dvc pull                # fetch data/02_shards from S3
uv run temporal-triage unpack                      # tars → loose store + report
( cd ../viewer && npm install )                     # first time only
make viewer                                         # browse at localhost:3000
```

`triage/` pulls the pyro-annotator's unannotated backlog (read-only), scores it
with the model, and splits it into **To Review** (worth a human's eyes) and
**Unlabel** (auto false-positive) buckets, browsable in the viewer. The commands
above are the *consumer* flow (no annotator credentials, no model, no Docker);
producing new data needs credentials — see `triage/README.md`.

### Try the models in a browser

```bash
cd demo && make install && make run     # http://localhost:7860
```

`demo/` is a Gradio app mirrored to the HuggingFace Space
[`pyronear/Pyronear-Wildfire-Detection`](https://huggingface.co/spaces/pyronear/Pyronear-Wildfire-Detection):
one tab for the single-frame detector (`pyronear/yolov11s`), one for this
repo's temporal model on a whole sequence. Each release tag syncs the folder to
the Space (`HF_TOKEN=... make push` does it by hand). See `demo/README.md`.

## Origin

Ported from the Pyronear [`vision-rd`](https://github.com/pyronear/vision-rd)
research repo's `bbox-tube-temporal` work:

- `core/` — from [`lib/bbox-tube-temporal`](https://github.com/pyronear/vision-rd/tree/main/lib/bbox-tube-temporal)
- `train/` and `eval/` — from [`experiments/temporal-models/bbox-tube-temporal`](https://github.com/pyronear/vision-rd/tree/main/experiments/temporal-models/bbox-tube-temporal)

## License

This project is released under the [GNU AGPL-3.0](LICENSE) because it depends on [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0) for the YOLO detector. We would prefer a permissive license and may relicense if this dependency is removed.
