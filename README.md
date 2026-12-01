# Tujya

[![ci-tests](https://github.com/melekbouabid/syRX/actions/workflows/ci-tests.yml/badge.svg)](https://github.com/melekbouabid/syRX/actions/workflows/ci-tests.yml)
[![docker-build](https://github.com/melekbouabid/syRX/actions/workflows/docker-build.yml/badge.svg)](https://github.com/melekbouabid/syRX/actions/workflows/docker-build.yml)

Tujya is a decision-support platform for drug and dietary-supplement manufacturers. It checks
interactions between active ingredients (DDInter), predicts molecule toxicity (Tox21), answers
questions over official drug labels and the scientific literature with a cited RAG assistant,
and uses computer vision to flag look-alike risks with existing pills and to read packaging text
(OCR). The full MLOps lifecycle is automated (DVC, MLflow, ONNX, Docker Compose, GitHub Actions
CI/CD). Student project evaluated in two modules: **Vision & MLOps** and **AI Engineering**.

**Who it is for.** R&D and quality teams of drug and supplement manufacturing sites: Tujya gives
them quick, cited access to drug labels, the scientific literature and interaction data, to make
their daily checks easier.

**Problem solved.** Before producing a new medicine or supplement, a lab must check its
ingredients' interactions, their toxicity and whether its pill could be confused with an existing
product. This information is scattered across interaction databases, official labels, the
literature and pill image catalogues; Tujya gathers it in one tool with cited sources to speed up
and secure the first checks.

| Function | Where |
|---|---|
| Interactions between active ingredients (DDInter) | `POST /api/interactions` ([medicines.py](backend/app/routers/medicines.py)); Scanner page, interactions report |
| Molecule toxicity (Tox21 assays) | `POST /api/toxicity` ([toxicity.py](backend/app/routers/toxicity.py), model in [src/models/toxicity/](src/models/toxicity/)); Toxicity page |
| Cited RAG assistant (openFDA labels, PubMed, DDInter) | `POST /api/chat` ([chat.py](backend/app/routers/chat.py), agent in [src/agent/](src/agent/), RAG in [src/rag/](src/rag/)); chat panel of the Scanner page |
| Drug labels and literature with their citations | `GET /api/documents` ([documents.py](backend/app/routers/documents.py)); Documents page |
| Look-alike risk: a pill photo matched against 380 existing US pills (YOLO11s detection, EfficientNetV2-S top-5 with confidence) | `POST /api/scan`, `POST /predict`, `POST /predict/visualize` ([scan.py](backend/app/routers/scan.py), [vision.py](backend/app/routers/vision.py)); Scanner page (upload or webcam) |
| Packaging text (OCR) and the box's ingredients | `POST /api/scan` on a medicine box ([boxes.py](backend/app/boxes.py), OCR in [src/models/ocr/](src/models/ocr/)); Scanner page |

**Scope and limits.** Decision support and first checks only, not a regulatory validation. The
data cover marketed products (US pills from NLM C3PI, DDInter). The assistant never gives doses
(and never says a combination is safe); a pill match is a suggestion, always shown with its
confidence.

**Contents:** [Architecture](#architecture), [Pipeline](#pipeline),
[Deep learning](#deep-learning), [Installation](#installation-one-command),
[Documentation](#documentation), [Tests](#tests-and-checks),
[Repository layout](#repository-layout), [Contributing](#contributing)

## Team

- Melek Bouabid
- Mohamed Raed Bouhali
- Ilef Ben Hassen

## Architecture

Two halves joined by the MLflow Model Registry: an **offline** half that prepares the data and
trains the models, and an **online** half, the web application, that only runs ONNX models for
vision (no PyTorch in the API image).

```mermaid
flowchart TB
  subgraph offline["Offline: data and training"]
    direction LR
    src["Sources<br/>C3PI photos, openFDA,<br/>PubMed, DDInter"] --> spark["PySpark + DVC<br/>clean, split, augment, chunk"]
    spark --> kaggle["Kaggle GPU<br/>PyTorch, Ultralytics, Optuna"]
    kaggle --> mlf["MLflow :5000<br/>runs + Model Registry"]
    mlf --> opt["ONNX variants<br/>FP32, FP16, INT8"]
  end
  subgraph online["Online: the application (Docker Compose)"]
    direction LR
    user["Browser"] --> fe["frontend<br/>React + nginx :8080"]
    fe --> be["backend<br/>FastAPI :8000"]
    be --> onnx["ONNX Runtime<br/>detector, classifier, OCR"]
    be --> agent["LangGraph agent<br/>tools + safety rules"]
    be --> pg[("PostgreSQL :5432<br/>accounts, medicine tables")]
    agent --> pg
    agent --> qd[("Qdrant :6333<br/>RAG index")]
    agent --> ol["Ollama :11434<br/>qwen2.5:3b, bge-m3"]
  end
  opt -. "registry publish" .-> onnx
  spark -. "rag-init: chunks" .-> qd
  src -. "pharma-init: medicine tables" .-> pg
```

Services, ports and the sequence diagrams of a photo and of a question:
[docs/architecture.md](docs/architecture.md).

### Technologies

| Layer | Technologies | Role |
|---|---|---|
| Frontend | React 19, TypeScript 7, Vite 8, Tailwind CSS 4, React Router 7, Three.js, nginx | web app in French and English: scanner, chat, documents, toxicity, monitoring, admin |
| Backend | Python 3.12, FastAPI, Uvicorn, SQLAlchemy 2, Pydantic, Argon2id | REST API, accounts, streamed chat (Server-Sent Events) |
| Deep learning (training) | PyTorch, torchvision, Ultralytics 8.4, Optuna 5, Kaggle Tesla T4 | train and tune the detectors and the classifiers |
| Deep learning (serving) | ONNX, ONNX Runtime (CPU), OpenCV, NumPy, RapidOCR 3.10 | inference in the API |
| LLM and RAG | Ollama, qwen2.5:3b, bge-m3, LangGraph, LangChain, MCP, fastembed (BM25) | cited assistant, every model runs locally |
| Other machine learning | LightGBM, RDKit | toxicity on molecular fingerprints |
| Databases | PostgreSQL 16 (pgvector image), Qdrant 1.20 | application and medicine tables; vector index |
| Data | PySpark 4.1.1, DVC 3.67, pandas, PyArrow, httpx, tenacity | big-data jobs, data versions, polite collection |
| MLOps | MLflow 3.17.2, DVC, Docker Compose, GitHub Actions, pre-commit | tracking, Model and Prompt Registry, reproducibility, CI |
| Evaluation | RAGAS 0.4.4, MLflow GenAI, phi4-mini (local judge), SciPy | retrieval, generation and drift measurements |
| Quality | pytest, Vitest, Playwright, ruff, black, flake8, mypy, ESLint | tests, screenshots, linters |

## Pipeline

### Offline 1: vision (from raw photos to served models)

```mermaid
flowchart LR
  raw["C3PI photos"] --> clean["clean<br/>+ split"] --> aug["augment<br/>+ auto-label"] --> train["Optuna<br/>+ training"] --> track["MLflow"] --> champ["champion"] --> onnx["ONNX"] --> api["API"] --> drift["drift<br/>monitor"]
```

| Step | What happens | Code or DVC stage |
|---|---|---|
| 1. Index | reads the C3PI archive (133,458 images, 4,974 products); a product with at least 20 consumer photos becomes a class: **380 classes** | `spark_index` |
| 2. Clean | size, brightness, SHA-1 and perceptual-hash checks on 20,330 images; 3 rejected | `spark_quality` |
| 3. Split | by **shooting session** (15 % test, 15 % validation), so near-identical photos never cross splits: 0 leakage found | `spark_split` |
| 4. Augment | rare classes brought up to 40 train images (rotation, new background, brightness, blur); train images only | `spark_augment` |
| 5. Label and crop | boxes from classical computer vision (C3PI has none): 7,571 train photos for the detector, 15,424 train crops for the classifier | `prepare_detect_v2`, `prepare_classify_v2` |
| 6. Train | 5 detectors and 6 classifiers on Kaggle, hyperparameters searched with Optuna, export to ONNX | [detection/runner.py](src/models/detection/runner.py), [classification/runner.py](src/models/classification/runner.py) |
| 7. Track and select | every run and trial in MLflow; `promote_if_better` gives the alias `champion` | [registry.py](src/models/registry.py) |
| 8. Optimise | FP16 and INT8 variants measured against FP32 | [optimize.py](src/models/optimize.py) |
| 9. Publish | the served ONNX files are copied into `models/` with their SHA-256 | `python -m src.models.registry publish` |
| 10. Monitor | eight numbers per scanned photo, compared with the validation photos (KS test + PSI) | `drift_reference`, [drift.py](backend/app/drift.py) |

`dvc repro` reruns only the stages whose inputs changed ([dvc.yaml](dvc.yaml),
[params.yaml](params.yaml)). Details: [module 1](docs/module1/README.md), [data](docs/data.md).

### Offline 2: RAG (from documents to a searchable index)

```mermaid
flowchart LR
  docs["openFDA labels<br/>PubMed abstracts<br/>DDInter pairs"] --> ext["extract<br/>+ metadata"] --> chunk["chunks of at most<br/>1,500 characters"] --> emb["bge-m3 dense<br/>+ BM25 sparse"] --> qd[("Qdrant<br/>27,302 chunks")]
```

13,660 documents about 175 ingredients, cleaned and deduplicated by the Spark job `spark_rag`.
Dosage sections are never stored. Indexing is idempotent: only a chunk whose text changed is
embedded again. Details: [module 2](docs/module2/README.md).

### Online: what happens on a request

**A photo** (`POST /api/scan`)

1. The detector (YOLO11s) finds every pill: confidence at least 0.25, non-maximum suppression at
   IoU 0.7.
2. Each pill is cut out as a square with a 20 % margin, exactly like the training crops.
3. The classifier (EfficientNetV2-S) returns the 5 most probable of the 380 classes.
4. OCR reads the printed text, and `decide_kind` labels the photo: pill, medicine box, or refused.
5. The active ingredients and their sources come from PostgreSQL. Below 0.85 of top-1
   probability, the app asks the user to confirm the pill.

**A question** (`POST /api/chat`)

1. Drug names are detected (brands resolved to ingredients); a dose question is refused before
   any LLM call.
2. The LLM chooses its tools (documents, interactions, brand, drug information, toxicity); a
   document search first rewrites the question into an English query. The MCP server exposes the
   same tools, plus pill identification.
3. Hybrid search in Qdrant: dense and BM25 results fused by reciprocal rank fusion, the 5 best
   passages kept.
4. qwen2.5:3b writes the answer with numbered citations.
5. A safety node written in code removes dose and "safe" sentences, checks the citations and adds
   the disclaimer; the answer is streamed sentence by sentence.

## Deep learning

### Which models, and how we use them

| Task | Model | Family | Origin | Served |
|---|---|---|---|---|
| Find the pills | **YOLO11s** | one-stage CNN detector | COCO weights, **fine-tuned by us** on one class (`pill`) | yes |
| Identify the pill | **EfficientNetV2-S** | CNN classifier | ImageNet weights, **fine-tuned by us** on 380 classes | yes |
| Read the box | **RapidOCR** (PP-OCRv4 mobile, detection + recognition) | OCR networks in ONNX | pretrained, used as is | yes |
| Embed text | **bge-m3** (1,024 dimensions) | multilingual Transformer encoder | pretrained, used as is | yes |
| Rewrite, choose tools, answer | **qwen2.5:3b** | Transformer LLM | pretrained, used as is (prompt v1, temperature 0.1) | yes |
| Embed text, tuned | bge-m3 fine-tuned | same encoder | **fine-tuned by us** on Kaggle | no, measured only |
| Rerank passages | MiniLM-L-6 / L-12, bge-reranker-base | Transformer cross-encoders | pretrained | no, too slow on the CPU |

Not deep learning: the toxicity tool (12 LightGBM models on Morgan fingerprints, mean test
ROC-AUC 0.7252) and the automatic pill boxes (classical computer vision).

### Architectures compared

Every model is scored by the same code on the same **comparison split** (test sessions the first
models never saw) and timed on the same CPU. The champion is in bold.

| Detector (995 photos) | Type | mAP@[.5:.95] | mAP50 | Precision | Recall | CPU ms | Parameters (M) |
|---|---|---:|---:|---:|---:|---:|---:|
| **YOLO11s** | one-stage | **0.8885** | 0.9739 | 0.952 | 0.936 | 63.0 | 9.5 |
| YOLOv10n | one-stage | 0.8860 | 0.9760 | 0.949 | 0.946 | 21.9 | 2.3 |
| YOLOv8s | one-stage | 0.8830 | 0.9747 | 0.950 | 0.941 | 69.7 | 11.2 |
| YOLOv8n | one-stage | 0.8774 | 0.9750 | 0.947 | 0.942 | 24.2 | 3.2 |
| Faster R-CNN (ResNet-50 FPN) | two-stage | 0.8218 | 0.9723 | 0.951 | 0.944 | 420.9 | 41.3 |

| Classifier (1,131 crops, 380 classes) | Type | Top-1 | Top-5 | Macro F1 | CPU ms | Parameters (M) |
|---|---|---:|---:|---:|---:|---:|
| **EfficientNetV2-S** | CNN, pretrained | **0.9089** | 0.9841 | 0.8790 | 17.6 | 20.6 |
| ResNet-50 | CNN, pretrained | 0.9027 | 0.9673 | 0.8665 | 18.6 | 24.3 |
| ConvNeXt-Tiny | CNN, pretrained | 0.8966 | 0.9814 | 0.8609 | 32.7 | 28.1 |
| YOLO11s-cls | CNN, pretrained | 0.8594 | 0.9646 | 0.8021 | 4.5 | 5.9 |
| ViT-B/16 | Vision Transformer, pretrained | 0.8515 | 0.9752 | 0.7888 | 84.9 | 86.1 |
| Baseline CNN (4 blocks) | CNN, from scratch | 0.3669 | 0.6101 | 0.2673 | 11.4 | 2.8 |

The baseline shows what transfer learning brings: on the same data, a small network trained from
scratch reaches 0.37 of top-1, the pretrained ones 0.85 to 0.91. Full tables with the v1 models
and MLflow run ids: [docs/module1/results.md](docs/module1/results.md).

### Training techniques

Ranges are the Optuna search spaces ([config/hpo/](config/hpo/)); the winning values of each model
are in its MLflow run. The detector column describes the YOLO models.

| Technique | Classifiers ([torch_backend.py](src/models/classification/torch_backend.py)) | Detectors ([yolo_backend.py](src/models/detection/yolo_backend.py)) |
|---|---|---|
| Transfer learning | ImageNet weights, new 380-class layer (baseline CNN: none) | COCO weights, one class |
| Fine-tuning | **two phases**: head only, then the last blocks of the backbone (their number is searched) at 0.03 to 0.5 times the head's learning rate; frozen blocks keep their batch-norm statistics | Ultralytics fine-tuning |
| Optimiser | AdamW, no weight decay on biases and normalisation layers | SGD or AdamW (searched) |
| Learning rate | constant for the head, then cosine decay to 1 % | initial value searched, Ultralytics schedule |
| Loss | cross-entropy on soft targets; class weights, or **focal loss** (gamma 2) with class weights, when the search picks them | Ultralytics detection loss, unchanged |
| Augmentation (train only) | rotation of +/-180 degrees, random resized crop, RandAugment, **MixUp or CutMix** | mosaic, MixUp, HSV jitter, flips |
| Regularisation | label smoothing, weight decay, early stopping on validation top-1 | early stopping on validation |
| Stability and speed | mixed precision (FP16), gradient clipping at 5, fixed seed | deterministic mode, fixed seed |
| Input | 192 or 224 px crops (128 to 192 for the baseline, 224 for ViT) | 480 or 640 px photos |

- **No mirror flips for the classifiers:** a mirrored imprint never occurs on a real pill. The
  detector only locates pills, so it may flip.
- **Class imbalance:** 10 to 80 train crops per class, handled by offline augmentation, then by
  class weights or focal loss.
- **Search:** Optuna TPE, 8 to 16 trials per model, each on 20 to 50 % of the train set and scored
  on the validation split; the best trial is retrained on the whole train split. Hyperparameters
  are never chosen on the test split.
- The Faster R-CNN backend (`src/models/detection/fasterrcnn.py`) belongs to its experiment
  branch and is not on `main`; its results are kept in MLflow.

### Evaluation, explainability and optimisation

- **Metrics:** mAP@[.5:.95], mAP50, precision and recall for detection; top-1, top-5 and macro F1
  for classification; latency and size for both.
- **Champion rule:** a new model must beat the champion by at least 0.005 on the main metric. A
  classifier must also stay within 0.01 of the v1 champion on the 150 v1 classes.
- **Grad-CAM** ([gradcam.py](src/utils/gradcam.py)) shows where the classifier looks, for CNNs and
  for ViT (tokens reshaped to a grid). It is computed offline, since it needs gradients.
- **ONNX:** the exports are checked against PyTorch. **FP32 is served**: FP16 is under the 5 %
  speed-up threshold (3.9 % and 1.1 %); INT8 loses 0.012 to 0.132 of accuracy and is slower on
  this CPU.
- **OCR:** RapidOCR finds an active ingredient on 76.7 % of the boxes against 48.0 % for EasyOCR,
  and runs in ONNX without PyTorch.

### Deep learning for text (RAG)

- **Retrieval:** three embedding models (bge-m3, multilingual-e5-base, all-MiniLM-L6-v2), several
  chunk sizes and rerankers compared on 85 questions. Served: bge-m3 dense + BM25 + query
  rewriting, MRR 0.839, about 0.4 s per question.
- **Embedding fine-tuning:** bge-m3 on Kaggle (2 epochs, learning rate 1e-5, batch 64, FP16). Dense
  MRR goes from 0.833 to 0.916, but it is **not served**: its training pairs come from the same
  corpus as the benchmark, and it needs PyTorch.
- **Generation:** qwen2.5:3b against llama3.2:3b, two prompts, 96 questions. RAGAS faithfulness
  0.93, from a local judge that agrees only fairly with human labels (Cohen's kappa 0.312), so
  this score is likely optimistic. Safety rules: 0 dose sentences, 0 "safe" sentences.

Full tables and limits: [docs/module2/results.md](docs/module2/results.md). Why each choice was
made: [docs/decisions.md](docs/decisions.md).

## Installation (one command)

Prerequisites: Docker Desktop (an NVIDIA GPU helps Ollama), the DVC data and the published models.

```bash
git clone https://github.com/melekbouabid/syRX.git && cd syRX
cp .env.example .env                               # contact e-mail for the data pipeline, project name
dvc pull                                           # data from the DVC remote
python -m src.models.registry publish              # served ONNX models from the Model Registry -> models/
docker compose up --build                          # the whole application
```

On the first start `rag-init` pulls the Ollama models and indexes the corpus in Qdrant (a few
minutes); scan and interactions work right away. Without a GPU:
`docker compose -f docker-compose.yml -f infra/ollama/cpu.yml up -d`. `docker compose down`
keeps the volumes.

| Address | What |
|---|---|
| http://localhost:8080 | web app (Scanner, chat, Documents, Monitoring, Toxicity) |
| http://localhost:8000/docs | Swagger UI of the API ([docs/api.md](docs/api.md)) |
| http://localhost:5000 | MLflow: experiments, Model Registry, Prompt Registry |
| http://localhost:6333/dashboard | Qdrant dashboard: indexed chunks and their metadata (the bare port only returns a JSON version string) |
| http://localhost:8081 | Adminer: PostgreSQL in the browser (login below) |
| http://localhost:8090 | Spark master UI (`docker compose --profile spark up -d`) |

PostgreSQL login in Adminer: System `PostgreSQL`, Server `postgres`, Username `tujya`, Password: the value of `POSTGRES_PASSWORD` in `.env` (default `tujya`), Database `tujya` (app tables) or `mlflow` (MLflow tracking).

An administrator opens these tools from the **Tools** section of the admin dashboard (one card
per tool, each in a new tab, on the host the app is opened from):

![Tools section of the admin dashboard](docs/screenshots/39-admin-tools.jpg)

Demo accounts created on the first start: `user@gmail.com` / `user` and `admin@gmail.com` /
`admin` (change the latter before any other use, `backend/.env.example`).

| Cited answer of the agent | Swagger |
|---|---|
| ![Chat answer](docs/screenshots/09-chat-answer.jpg) | ![Swagger](docs/screenshots/07-swagger.jpg) |

## Documentation

| | |
|---|---|
| [Module 1: vision and MLOps](docs/module1/README.md) | data -> Kaggle + Optuna -> MLflow -> comparison -> champion -> ONNX -> API -> drift -> OCR; [results](docs/module1/results.md) |
| [Module 2: AI engineering](docs/module2/README.md) | corpus -> chunking -> Qdrant -> retrieval -> rewriting -> reranking -> RAG chain -> agent and MCP -> evaluation; [results](docs/module2/results.md) |
| [Data](docs/data.md) | sources, licences, counts before / after, cleaning, split without leakage, PySpark |
| [Key decisions](docs/decisions.md) | the main choices and the evidence behind them |

## Tests and checks

```bash
uv venv .venv -p 3.12 && uv pip install -p .venv -r requirements-dev.txt   # project venv
python -m pytest                                # tests of src/ (tests/)
cd backend && python -m pytest && cd ..         # API tests (backend/tests/)
python -m pytest tools/tests                    # Git hooks
cd frontend && npm ci && npm ci --prefix eslint && npm test && npm run lint && npm run build && cd ..
ruff check . && ruff format --check . && mypy
dvc status                                      # data and pipeline up to date
```

The CI ([.github/workflows/](.github/workflows/)) runs the same checks and builds the Docker
images without publishing them.

## Repository layout

```text
backend/            FastAPI app (app/) and its tests (tests/)
frontend/           React app (Vite, Tailwind), Vitest tests, screenshot scripts
src/
  data/             C3PI download, auto-labels, datasets, Spark jobs, polite data pipeline
  models/           training, Kaggle runners, comparison, ONNX export, quantization, Registry
  rag/              corpus, chunking, Qdrant index, retrieval, reranking, query rewriting
  agent/            LangGraph agent, tools, safety rules, MCP server
  evaluation/       retrieval and generation benchmarks, their result files
  utils/            MLflow helpers, Grad-CAM
tests/              tests of src/
config/             class tables, splits, search spaces, RAG grid, brand table
data/               DVC-tracked data (raw/, processed/, external/), never in git
notebooks/          summary notebooks of both modules, Kaggle training notebooks
infra/              MLflow, PostgreSQL, Ollama and Spark images and settings
tools/              Git hooks and their tests
docs/               documentation (this README links every page)
docker-compose.yml  the whole stack; dvc.yaml + params.yaml: the DVC pipeline
```

## Contributing

- Branches: `main` is always stable; work happens on `feature/<topic>`, `fix/<topic>`,
  `refactor/<topic>`, `docs/<topic>`, `chore/<topic>` and one `experiment/<model>` branch per
  training experiment, merged with `git merge --no-ff`.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):
  `type(scope): description`, with type `feat`, `fix`, `exp`, `data`, `docs`, `refactor`,
  `chore`, `test`, `ci`, `perf` or `style`.
- Hooks ([.pre-commit-config.yaml](.pre-commit-config.yaml), install with
  `pre-commit install --hook-type pre-commit --hook-type commit-msg`): ruff, ESLint, notebooks
  without outputs, no hard-coded secret, commit message format.
- Annotated tags mark validated milestones; models are versioned in the MLflow Model Registry
  (aliases `champion`, `challenger`, `served`), data with DVC.
