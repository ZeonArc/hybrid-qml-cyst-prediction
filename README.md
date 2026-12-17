# Hybrid Classical-Quantum Machine Learning System for Automated Cyst Disease Prediction

A research prototype that classifies CT-style medical images into Normal Tissue, Cystic Lesion (Cyst) and
Solid Mass / Tumor with a pretrained ResNet-18 feature extractor feeding a 4-qubit variational quantum
classifier (VQC) simulated with PennyLane. It exposes Grad-CAM explanations and quantum telemetry through a FastAPI
service and a React dashboard.

> **Not a medical device.** Educational/academic prototype. No clinical validation and no regulatory review. A first
> training run exists locally (git-ignored) and is weak, especially for the Tumor class (see "Results so far" and
> "Verification status"). The three ablations (§9c to 9e) found no detectable benefit from the quantum head or from a larger circuit. Outputs must never
> be used for diagnosis, treatment or triage.

Specification: `Hybrid QML Cyst Disease Prediction - Project Documentation.pdf` (not included in this repository). Full technical documentation:
[`docs/Project_Documentation.docx`](docs/Project_Documentation.docx).

## 1. Architecture

```
image (PNG / JPEG / DICOM, ≤ 10 MB)
  → decode (content-sniffed) → resize 224×224 → CLAHE (LAB L-channel) → ImageNet normalisation
  → ResNet-18 (layers 1-3 frozen, layer4 fine-tuned) → 512-d
  → bottleneck 512→64→BN→ReLU→Dropout→4 → tanh·π          angles θ ∈ [-π, π]
  → VQC (lightning.qubit): H → RY(θ) → 3 × [Rot per qubit + ring CNOT] → ⟨Z₀…Z₃⟩ ∈ [-1, 1]   (36 parameters)
  → Linear(4→3) → logits → softmax (reporting only) / cross-entropy (training)
side outputs: Grad-CAM on resnet.layer4[-1] · telemetry (angles, ⟨Z⟩) · latency
```

Deliberate differences from the PDF: one canonical class order; CLAHE in training *and*
inference; true ring-CNOT ansatz via `StronglyEntanglingLayers(ranges=[1]*L)`; frozen BatchNorm kept in eval mode; Grad-CAM
via `autograd.grad` in a single pass; restricted CORS; 503 instead of random weights when no checkpoint exists. The
Hadamard before the RY embedding is kept for spec fidelity but is mathematically a fixed π/2 shift of the angle (it can be
removed with `--no-hadamard`). With `diff_method="best"`, PennyLane resolves to adjoint differentiation on
`lightning.qubit` (exact, simulator-only); the spec's parameter-shift rule is the hardware-compatible equivalent.

## 2. Project structure

```
backend/   config.py · qml_architecture.py · gradcam_utils.py · dataset.py · prepare_dataset.py · random_split.py (control)
           train_hybrid.py · evaluate.py · ablations.py · inference.py · schemas.py · main.py · weights/
frontend/  React + Vite + TS dashboard (see frontend/README.md)
tests/     test_model.py · test_preprocessing.py · test_api.py · test_random_split.py · conftest.py
dataset/   train|val|test / Normal|Cyst|Tumor   (not committed)
outputs/   training curves, evaluations, ablations (not committed)
docs/      Project_Documentation.docx
```

## 3. Setup

Requires Python ≥ 3.10 and Node ≥ 20. Use a virtual environment.

Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
GPU: install the CUDA build of PyTorch from pytorch.org first if you want GPU training of the classical part. The quantum
simulator always runs on CPU. `pennylane-lightning` has no prebuilt wheel on some platforms/Python versions; the code
falls back to `default.qubit` automatically (set `--quantum-device default.qubit`).

Optional configuration: copy `.env.example` to `.env`.

Tested versions (one machine, Windows 11, Python 3.14.7; GPU: RTX 3050 6 GB): torch 2.14.1+cu130 and torchvision
0.29.1+cu130 (an earlier set of 70 tests also passed on the CPU build torch 2.15.0 / torchvision 0.29.2), pennylane 0.45.1,
pennylane-lightning 0.45.0, fastapi 0.162.0, opencv 5.0.0, scikit-learn 1.9.1, numpy 2.5.4, Pillow 13.0.0, pydicom 3.0.2.
On Linux, only the backend tests were run, once, in a CPU-only cloud container (90 passed, the 2 GPU tests skipped);
training and the dashboard were not run there. macOS was not tested, and Python 3.10 to 3.13 were not tested on Windows.

## 4. Dataset

Use a publicly available, appropriately licensed dataset and check its licence and terms on the source page yourself.
Suggested (from the spec): Kaggle *"CT KIDNEY DATASET: Normal-Cyst-Tumor and Stone"* (≈12 k CT images; use the Normal, Cyst
and Tumor folders, ignore Stone). Download it manually (Kaggle login required); nothing is downloaded by this project.

```bash
# raw download: <raw>/Normal, <raw>/Cyst, <raw>/Tumor (other folders ignored)
python -m backend.prepare_dataset --source <raw> --dest dataset --val 0.15 --test 0.15 --seed 42
python -m backend.dataset --data-dir dataset          # re-check counts, corrupt files, cross-split duplicates
```
`prepare_dataset` decodes every file, groups exact and near-duplicate images (SHA-1 + 256-bit perceptual dHash, Hamming ≤ 8,
optional `--group-regex` for patient ids) and assigns *whole groups* to a split. Limitation: this dataset has no patient
identifiers, so patient-level separation cannot be guaranteed; slices of one patient may still land in different splits.
Training aborts if duplicates are found across splits (override: `--allow-leakage`).

*Threshold choice (measured on the real data):* an initial 64-bit hash with distance ≤ 3 chained 11,069 slices into 52
giant groups and skewed the splits, so it was rejected. With 256 bits, no cross-class pairs exist up to 9 bits (first at
10) and groups at ≤ 8 bits stay small (largest 300 images), giving 188 groups and ≈70/15/15 per class. The final split
(train 7,729 / val 1,676 / test 1,664; Normal/Cyst/Tumor) has 0 corrupt files and 0 exact or near duplicates across
splits. Heavy JPEG re-compression (≈ quality 70) is *not* caught.

## 4b. Scan types (several modalities and organs)

The system is not limited to kidney CT. `backend/scan_types.py` registers each scan type (modality + organ +
label set); every scan type has its own dataset folder, its own checkpoint and its own evaluation report, and the
dashboard has a scan-type picker. A model is never served for a scan type it was not trained on (the checkpoint's
class order is checked on load).

| Key | Modality | Organ | Classes | Data | Status |
|---|---|---|---|---|---|
| `kidney_ct` | CT | Kidney | Normal, Cyst, Tumor | CT KIDNEY DATASET (Islam et al., 2022) | trained (§9) |
| `ovary_us_otu` | Ultrasound | Ovary | 8 ovarian tumour types incl. chocolate, simple and dermoid cysts | MMOTU OTU_2d (Zhao et al., 2022) | trained (§9g): macro-F1 0.43 |
| `ovary_us_pcos` | Ultrasound | Ovary | Normal, PCOS | Kaggle "PCOS detection using ultrasound images" | trained, shortcut: demo only (§9g) |

Adding a new scan type = one entry in `backend/scan_types.py` (plus an importer if the download is not already in
class folders); no frontend change is needed. The OTU_2d category order was checked against the MMOTU paper (categories 0, 1, 2, 5 =
chocolate cyst, serous cystadenoma, teratoma, normal ovary).

```bash
# 1. raw download -> class folders (links, no copies; any split shipped with the data is discarded)
python -m backend.import_datasets ovary_us_pcos --source raw/ovary_pcos --dest raw/ovary_us_pcos_classes
# 2. group-aware split (near-duplicates kept together) -> datasets/ovary_us_pcos/{train,val,test}
python -m backend.prepare_dataset --scan-type ovary_us_pcos --source raw/ovary_us_pcos_classes
# 3. train -> backend/weights/ovary_us_pcos.pth, outputs/ovary_us_pcos/training/
python -m backend.train_hybrid --scan-type ovary_us_pcos --balanced-loss
# 4. restart the API; the dashboard lists the new model as ready
```

MMOTU instead uses the authors' released split, because the near-duplicate hash cannot separate its frames (§9g):

```bash
python -m backend.import_datasets ovary_us_otu --official-split --source raw/ovary_mmotu/MMOTU/OTU_2d --dest datasets/ovary_us_otu
python -m backend.train_hybrid --scan-type ovary_us_otu --epochs 60 --patience 15 --balanced-loss --skip-leakage-check
```

All CLIs (`prepare_dataset`, `train_hybrid`, `evaluate`, `ablations`) accept `--scan-type` (default `kidney_ct`).
The API takes `?scan_type=` on `/api/v1/predict` and `/api/v1/model-info` and lists all types at
`GET /api/v1/scan-types`; without the parameter it serves the kidney CT model as before.

## 5. Training and evaluation

```bash
python -m backend.train_hybrid --epochs 15 --batch-size 16 --lr 1e-3        # downloads ImageNet ResNet-18 weights on first use
python -m backend.evaluate --split test                                      # metrics, confusion matrix, ROC, latency
```
- AdamW, cross-entropy (`--balanced-loss` optional), layer4 learning rate = `lr × 0.1`, seed-controlled
  (`--seed`, `--deterministic`), early stopping (`--patience`), checkpoint chosen on validation macro-F1
  (`--monitor accuracy|loss` also possible). The test split is evaluated only once, after training.
- Writes `backend/weights/best_hybrid_qnn.pth` and `outputs/training/` (history, curves, `test_evaluation/` with
  `metrics.json`, `predictions.csv`, `confusion_matrix.png`, `roc_curves.png`).
- Classical baseline: `--head classical --checkpoint-path backend/weights/classical.pth`.
- Metrics that cannot be computed (e.g. ROC-AUC with a missing class) are reported as `null` with a reason.

## 6. Ablation experiments

```bash
python -m backend.ablations a --epochs 10 --seeds 42 43 44                           # classical vs hybrid head
python -m backend.ablations b --qubits 2 4 6 8 --layers 1 2 3 4 --seeds 42           # width × depth (16 trainings per seed)
python -m backend.ablations c --fractions 0.1 0.25 0.5 1.0 --seeds 42 43 44          # low-data (nested stratified subsets)
```
Same data, preprocessing, optimiser and epoch budget in every run; val/test fixed. Output in `outputs/ablations/experiment_*/`:
`results.csv`, `summary.csv` (mean ± std over seeds), `parameter_shapes.csv`, plots. `--resume` skips finished runs,
`--dry-run` lists runs. No quantum advantage is assumed; report whatever the numbers show, including negative results.

Random-split control (§9f; leaks on purpose, never use it for reported performance):
```bash
python -m backend.random_split --source dataset --dest dataset_random              # same images, shuffled per image
python -m backend.ablations a --data-dir dataset_random --seeds 42 --allow-leakage --out-dir outputs/random_split_control
```

## 7. Run the application

```bash
# terminal 1 – API (from project root, venv active)
uvicorn backend.main:app --host 127.0.0.1 --port 8000
# terminal 2 – dashboard
cd frontend && npm install && cp .env.example .env.local && npm run dev      # http://localhost:5173
# production build: npm run build && npm run preview                         # http://localhost:4173
```
Server start is slow the first time (imports + model load happen before the port opens). Without a checkpoint the API
starts, `/health` reports `model_ready: false` and `/api/v1/predict` returns 503.

### API

| Endpoint | Purpose |
|---|---|
| `GET /` | service info |
| `GET /health` | always 200 while up; `model_ready` says whether a checkpoint is loaded |
| `GET /api/v1/model-info` | architecture, parameter counts, classes, limits, checkpoint provenance |
| `POST /api/v1/predict?gradcam=true` | multipart field `file` → prediction JSON |

Status codes: 200, 400 empty file, 413 too large (`QML_MAX_UPLOAD_MB`, default 10), 415 not PNG/JPEG/DICOM (checked by
content), 422 corrupt image / missing field, 503 model not ready, 500 generic (no stack traces returned).

```bash
curl -F "file=@scan.png" http://127.0.0.1:8000/api/v1/predict
```
Response shape (schema in `backend/schemas.py`, TypeScript mirror in `frontend/src/types/prediction.ts`): `diagnosis`,
`class_index`, `confidence_percent`, `class_probabilities` (percent, by class name), `quantum_telemetry`
{`num_qubits`, `num_layers`, `encoding_angles_rad[]`, `pauli_z_expectations[]`}, `gradcam_image_base64` (PNG data URI),
`gradcam_error`, `preprocessed_image_base64` (the 224×224 CLAHE image the model saw), `inference_latency_ms`,
`latency_breakdown_ms`, `is_smoke_test_checkpoint`.

## 8. Tests

```bash
python -m pytest tests -q          # backend (92 tests with a CUDA GPU; without one, 90 run and the 2 GPU tests are skipped)
cd frontend && npx tsc -b && npm run build
```
Covers: shapes (batch 1 and N), ⟨Z⟩ and angle bounds, 36-parameter circuit, qubit/depth variants, gradient flow, loss
decrease, frozen-BN behaviour, spec-default `lightning.qubit`+`best`, checkpoint round-trip / missing / corrupt /
class-order mismatch, Grad-CAM (valid PNG, hook removal, mode restoration, no `.grad` pollution), decoding of
PNG/JPEG/16-bit/RGBA/DICOM, corrupt and fake files, CLAHE, label mapping, leakage detection, API codes, CORS,
no random-weight fallback, and TypeScript/backend field parity.

## 9. Verification status (what has and has not been checked)

| Item | Status |
|---|---|
| 92 backend tests (pytest) | Passed on the machine above |
| Frontend `tsc -b` + `vite build` | Passed |
| Training / evaluate / prepare_dataset / ablations A, B, C CLIs end-to-end | Run first on tiny synthetic data (plumbing check) and then on the real dataset (rows below) |
| Browser run: upload → predict → Grad-CAM, telemetry, error states, offline state, 375 px layout | Done manually against a *smoke-test checkpoint* (random-init weights trained 3 epochs on synthetic images; the UI flags such checkpoints). The redesigned dashboard was then run against the real checkpoint and checked by hand by the project owner. There are no automated browser tests. |
| Real dataset (CT-Kidney, 11,069 images) split + validated | Done: 0 corrupt, 0 cross-split duplicates; patient-level separation unknown (no patient ids) |
| Real training (15 epochs max, balanced loss, seed 42, GPU) | Done once; early-stopped, best epoch 4. Results below. Single seed, single split, so no confidence intervals. |
| ImageNet weight download, CUDA (RTX 3050), 2 GPU tests | Done / passed |
| Experiment A (classical vs hybrid head, 3 seeds) on the real data | Done (≈ 1.6 h on this GPU); results in §9c. |
| Experiment C (low-data, 3 seeds) on the real data | Done (≈ 1.5 h; 100 % arm reused from Experiment A); results in §9d. |
| Experiment B (2/4/6/8 qubits × 1 to 4 layers, seed 42) on the real data | Done (≈ 4 h incl. an interrupted, resumed run; 4 × 3 cell reused from Experiment A); results in §9e. One seed per cell. |
| Random-split control (leaky image-level split, both heads, seed 42) | Done (≈ 35 min); results in §9f. One seed per head. |
| Ovarian ultrasound models (MMOTU 8-class; Kaggle PCOS) | Done, one seed each; §9g. The MMOTU model was retrained after its first test score had been seen. PCOS score is a shortcut, not a result. |
| Linux | Backend tests only, once, in a CPU-only cloud container: 90 passed, 2 GPU tests skipped |
| macOS; Python 3.10 to 3.13 on Windows | Not tested |
| Latency (`evaluate.py`, batch 1, random input, GPU) | forward ≈ 16.4 ms, forward + Grad-CAM ≈ 19.3 ms (median of 10). The earlier CPU numbers varied 6× with machine load. Full API request on GPU with the real checkpoint (curl, 9 sequential warm requests incl. HTTP, decode, CLAHE, model, Grad-CAM, PNG encoding): 36 to 54 ms wall-clock, 6 of 9 under 50 ms. On CPU under load it was ≈ 45 to 170 ms. Small sample on one laptop; the spec's "sub-50 ms end-to-end" is borderline on this GPU and not established in general. |
| API with the real checkpoint (`model-info`: not a smoke test) | Checked with 9 test-split images (3 per class): 4/9 correct (Normal 3/3, Cyst 1/3, Tumor 0/3), consistent with the confusion matrix; confident wrong answers (≈ 99 % "Normal" for tumors) show that softmax confidence is uncalibrated. The browser UI itself was exercised only with the smoke-test checkpoint. |
| Accessibility | Built with semantics/focus/contrast in mind; no formal audit |

## 9b. Results so far (one run, treat as preliminary)

Hybrid model (ResNet-18 + 4-qubit VQC), group-aware split, test set n = 1,664, best epoch 4 selected on validation
macro-F1. Raw files: `outputs/training/` (git-ignored).

| Metric | Value |
|---|---|
| Accuracy | 0.749 |
| Macro precision / recall / F1 | 0.706 / 0.669 / 0.676 |
| ROC-AUC (one-vs-rest, macro) | 0.813 (Normal 0.866, Cyst 0.993, Tumor 0.581) |

| Class | Precision | Recall | F1 | n |
|---|---|---|---|---|
| Normal | 0.715 | 0.918 | 0.804 | 759 |
| Cyst | 1.000 | 0.819 | 0.900 | 557 |
| Tumor | 0.403 | 0.270 | 0.324 | 348 |

Confusion matrix (rows = true Normal, Cyst, Tumor; columns = predicted): `[[697, 0, 62], [24, 456, 77], [254, 0, 94]]`.

How to read this: Cyst is detected well (AUC 0.99); Tumor is mostly predicted as Normal (254 of 348) and its AUC
is close to chance. Training accuracy reached 99.5 % while validation accuracy stayed at 55 to 80 %, i.e. the model
memorises training scans and generalises poorly to unseen groups. Possible causes (untested hypotheses): the
group-aware split removing slice-level leakage that inflates scores on this dataset; acquisition differences between
classes that the model uses as shortcuts; the 4-dimensional bottleneck; the quantum head. Experiment A (classical head
with the identical bottleneck) is the first step to separate these. A random, non-grouped split was not run at this point (it was run later, see §9f: both heads reach 100 %), so the
size of the leakage effect is unknown. §9c later showed that seed-to-seed variance alone moves macro-F1 between about 0.70 and 0.91, so this single run should not be read as the model's typical or best performance.

## 9c. Experiment A: classical vs hybrid head (3 seeds)

Same split, preprocessing, ResNet-18, 512→64→4 bottleneck, optimiser, balanced loss, ≤ 10 epochs, patience 4, checkpoint on
validation macro-F1; only the head differs (Linear(4→3) vs 4-qubit VQC + Linear(4→3)). Test set n = 1,664. Raw data:
`outputs/ablations/experiment_a/` (`results.csv`, `summary.csv`, `experiment_a.png`).

| Head | Accuracy | Macro precision | Macro recall | Macro-F1 | Macro ROC-AUC |
|---|---|---|---|---|---|
| Classical (n = 3 seeds) | 0.860 ± 0.051 | 0.842 ± 0.056 | 0.811 ± 0.089 | 0.811 ± 0.084 | 0.951 ± 0.030 |
| Hybrid / quantum (n = 3 seeds) | 0.848 ± 0.061 | 0.816 ± 0.075 | 0.799 ± 0.096 | 0.798 ± 0.098 | 0.915 ± 0.063 |

(mean ± sample standard deviation over seeds 42, 43, 44.)

Per run, test macro-F1 (Tumor recall): classical 0.767 (0.41), 0.908 (0.86), 0.757 (0.32); quantum 0.699 (0.22), 0.801
(0.52), 0.894 (0.79).

What this does and does not show:
- No detectable difference between the heads: the mean macro-F1 gap (0.013) is far smaller than the seed-to-seed spread
  (≈ 0.08 to 0.10). Three seeds cannot establish either head as better or worse; the hypothesis that the quantum head helps is
  not supported, nor refuted, by this experiment.
- Seed variance dominates. Identical recipes gave test macro-F1 from 0.70 to 0.91 and Tumor recall from 0.22 to 0.86, so
  single-run numbers (including §9b) are unreliable.
- Validation is a weak guide to test. The run with the lowest validation F1 (0.58) had the second-best test F1 (0.89).
  Val and test each contain only about 28 scan-groups (188 groups in total), so the effective sample size is closer to the
  number of groups than the number of images; image-level confidence intervals would be misleadingly narrow.
- Training time per run: classical 13 to 17 min, quantum 11 to 22 min (loaded laptop, not a controlled benchmark); the quantum head
  adds 36 trainable parameters to 8,426,963.
- Not done: more seeds, different splits/cross-validation by group. (Experiments B and C: §9e, §9d; random-split control: §9f.)
- `backend/weights/best_hybrid_qnn.pth` is the single §9b run (seed 42), which sits at the lower end of this range. It was
  not swapped for a better-scoring run, because choosing a checkpoint by test performance would contaminate the test set.

## 9d. Experiment C: low-data regime (3 seeds per cell)

Same recipe as Experiment A; training sets are class-stratified, nested subsets (10 % ⊂ 25 % ⊂ 50 % ⊂ 100 % for a given seed);
validation and test sets are fixed. The 100 % rows are the Experiment A runs (identical settings, copied, marked
`REUSED_FROM_EXPERIMENT_A.txt`). Raw data and plots: `outputs/ablations/experiment_c/`
(`summary.csv`, `experiment_c_performance_vs_data.png`, `experiment_c_learning_curves.png`).

| Training data | Classical macro-F1 | Hybrid macro-F1 | Classical ROC-AUC | Hybrid ROC-AUC |
|---|---|---|---|---|
| 10 % (773 images) | 0.798 ± 0.091 | 0.638 ± 0.264 | 0.966 ± 0.012 | 0.881 ± 0.078 |
| 25 % (1,932) | 0.786 ± 0.030 | 0.671 ± 0.046 | 0.952 ± 0.011 | 0.812 ± 0.086 |
| 50 % (3,864) | 0.845 ± 0.029 | 0.777 ± 0.098 | 0.962 ± 0.020 | 0.922 ± 0.056 |
| 100 % (7,729) | 0.811 ± 0.084 | 0.798 ± 0.098 | 0.951 ± 0.030 | 0.915 ± 0.063 |

What this does and does not show:
- The spec's hypothesis (better quantum F1 stability at 10 to 25 % data) is not supported. The hybrid head scored *lower*
  than the classical head at every data fraction, with the largest and most consistent gap at 25 % (0.671 ± 0.046 vs
  0.786 ± 0.030; the three hybrid runs were all below all three classical runs). At 10 % the hybrid head was also less
  *stable*: one seed collapsed to macro-F1 0.336.
- The classical baseline barely depends on data volume (macro-F1 0.79 to 0.85 from 10 % to 100 %), so with ImageNet features
  and this split, more data is not the main limit; generalisation to unseen scan-groups is (see §9b and 9c).
- Epoch budget is a confound. All runs were capped at 10 epochs. Several hybrid runs selected their best checkpoint
  at the final epoch (10 % seed 43, 25 % seed 42), i.e. they were still improving; no classical run did this beyond epoch 7.
  The hybrid head may simply train more slowly, so a fixed budget may disadvantage it. A longer budget or per-head tuning
  would be needed before calling it worse in principle.
- Three seeds, one split, eight cells compared: treat the 25 % gap as suggestive, not a formal significance result.
- Training time: hybrid runs took longer at the same data size (e.g. 50 %: 5 to 9 min vs 3 to 4 min classical).

## 9e. Experiment B: circuit width × depth (1 seed per cell)

Same recipe as Experiment A (≤ 10 epochs, patience 4, balanced loss, checkpoint on validation macro-F1), seed 42 for every
cell; only the number of qubits (2, 4, 6, 8) and variational layers (1 to 4) change. The bottleneck width equals the number of
qubits (512→64→n), so qubit count is confounded with the size of the classical feature bottleneck and of the final
Linear(n→3). The 4-qubit / 3-layer cell is the seed-42 run from Experiment A (copied, marked `REUSED_FROM_EXPERIMENT_A.txt`).
Raw data and plots: `outputs/ablations/experiment_b/` (`results.csv`, `summary.csv`, `parameter_shapes.csv`,
`experiment_b_f1.png`, `experiment_b_time.png`).

Test macro-F1 (macro ROC-AUC in brackets), n = 1,664 test slices:

| Qubits ↓ · layers → | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| 2 | 0.793 (0.896) | 0.737 (0.882) | 0.900 (0.965) | 0.799 (0.962) |
| 4 | 0.794 (0.959) | 0.832 (0.948) | 0.699 (0.843) | 0.847 (0.968) |
| 6 | 0.712 (0.935) | 0.780 (0.948) | 0.737 (0.878) | 0.779 (0.923) |
| 8 | 0.788 (0.948) | 0.865 (0.976) | 0.791 (0.955) | 0.850 (0.944) |

Circuit parameters range from 6 (2 qubits, 1 layer) to 96 (8 qubits, 4 layers) out of ≈ 8.43 M trainable. Training took
12 to 22 min per cell on the loaded laptop GPU with no clear growth with qubit count.

What this does and does not show:
- No trend with width or depth. Mean macro-F1 by qubits: 2 → 0.807, 4 → 0.793, 6 → 0.752, 8 → 0.823; by layers:
  1 → 0.772, 2 → 0.803, 3 → 0.781, 4 → 0.818. None is monotonic. The grid runs from 0.70 to 0.90 (mean 0.794 ± 0.056); 15 of the 16 cells
  lie inside the spread that *one* configuration showed across three seeds in Experiment A (0.70 to 0.89 for 4 qubits /
  3 layers), and the best cell (0.900) is only 0.006 above it.
  With one seed per cell, differences between cells cannot be separated from seed noise.
- The best cell (2 qubits, 3 layers, 0.900) is not a recommendation. Picking a configuration by test score would
  contaminate the test set, and validation cannot stand in for it here: across the 16 cells, validation macro-F1 and test
  macro-F1 were *negatively* correlated (Pearson r = −0.51, Spearman ρ = −0.46; the 2 × 3 cell had the fifth-lowest validation score of the 16, 0.595).
- Group-level bootstrap intervals for the 16 cells are 0.20 to 0.39 wide and all contain 0.757 to 0.849, so no cell can be
  separated from any other. Tumor recall ranged from 0.22 to 0.84 across cells.
- The spec default (4 qubits, 3 layers) scored lowest for this seed (0.699), but the same configuration reached 0.801 and
  0.894 with seeds 43 and 44 (§9c), so this is not evidence against it either.
- Epoch budget: two cells (4 × 1, 8 × 1) picked their best checkpoint at epoch 9 of 10, so they may have been still improving.
- Not done: more seeds per cell, fixing the bottleneck width while varying qubits, a hyper-parameter search on a separate
  validation scheme (e.g. group k-fold).

## 9f. Random-split control (how much does the split matter?)

**Control only: this split leaks on purpose.** `python -m backend.random_split` takes the same 11,069 images and shuffles
*individual images* into train/val/test (seed 42), keeping the per-class counts of every partition identical to the
group-aware split. Both heads were then trained once (seed 42, Experiment A recipe). Raw data:
`outputs/random_split_control/experiment_a/`; split and leakage statistics: `dataset_random/split_manifest.json`.

Leakage in the random split: 175 of 188 near-duplicate groups span more than one partition; 1,660 of 1,664 test images
(99.8 %) have a group-mate in the training set; the project's validator finds 243 exact and 26,133 near-duplicate pairs
across partitions (0 and 0 in the group-aware split).

| Split (seed 42) | Head | Accuracy | Macro-F1 | Tumor recall |
|---|---|---|---|---|
| Group-aware (§9c) | Classical | 0.829 | 0.767 | 0.41 |
| Group-aware (§9c) | Hybrid | 0.791 | 0.699 | 0.22 |
| Random, image-level | Classical | 1.000 | 1.000 | 1.00 |
| Random, image-level | Hybrid | 1.000 | 1.000 | 1.00 |

Both models classified all 1,664 test images correctly on the random split (validation accuracy was already 0.99 / 0.95
after one epoch).

What this does and does not show:
- The split, not the model, decides the headline number. Same code, seed, data and class counts: 100 % with an
  image-level split, 79 to 83 % with the group-aware one. The gap (0.23 to 0.30 macro-F1) exceeds the whole seed range on the
  group-aware split (0.70 to 0.91) and is about 20 times the classical-vs-hybrid gap in Experiment A.
- 100 % here is not tumour recognition. Almost every test slice has near-identical neighbours from the same scan in
  training, so the score measures recall of scans already seen. This is the likely reason accuracies near 99 % are
  reported on this dataset.
- It narrows the hypotheses of §9b. The 4-number bottleneck and the quantum head *can* separate the classes perfectly
  when test slices resemble training slices, so the weak Tumor result on the group-aware split is a problem of
  generalising to unseen scans, not of model capacity.
- Under a leaky split the head comparison is meaningless: both heads sit at the ceiling.
- Caveats: one seed per head (not repeated because the effect dwarfs seed noise); the two splits differ in more than
  duplicate leakage: the group-aware test set also holds scans that look different from the training scans, so the gap
  mixes both effects. Never report scores from `dataset_random/` as model performance.

## 9g. Other scan types: ovarian ultrasound (one seed each)

Same pipeline (ResNet-18 → 4 qubits × 3 layers → linear), balanced loss, seed 42, checkpoint on validation macro-F1.
Raw files: `outputs/ovary_us_otu/`, `outputs/ovary_us_pcos/` (git-ignored).

Ovarian tumour ultrasound (MMOTU OTU_2d, 8 classes). The near-duplicate hash used for kidney CT does not work on
these frames: images of *different* tumour types share identical 256-bit dHashes (11 cross-class pairs at distance 0;
at the kidney threshold of 8 one mixed-label group swallowed 871 of 1,469 images). That split was rejected
(`datasets/_rejected_ovary_us_otu_dhash_split/`). The authors' released split is used instead
(`python -m backend.import_datasets ovary_us_otu --official-split ...`): their 469 validation images are our test set,
their 1,000 training images are split 85/15 into train (849) and validation (151), stratified by class. All 1,469 files
are distinct by content; whether the released split keeps each patient on one side is not documented.

| Head (60 epochs max, patience 15) | Accuracy | Macro-F1 | Macro ROC-AUC | Best epoch |
|---|---|---|---|---|
| Hybrid (4-qubit VQC) — served model | 0.542 | 0.433 | 0.816 | 37 |
| Classical control (same bottleneck) | 0.537 | 0.431 | 0.798 | 33 |

Baselines: guessing a class at random would give accuracy 0.125 (one in eight), and always guessing the largest class
(110 of 469 test images) would give accuracy 0.235. For macro ROC-AUC chance is 0.5. Per-class recall (hybrid): normal ovary 0.82, chocolate cyst 0.66, serous cystadenoma 0.65,
theca cell tumour 0.48, teratoma 0.38, simple cyst 0.32, high-grade serous 0.13, mucinous cystadenoma 0.09; the rare
classes are the weak ones. A first run with the kidney budget (20 epochs, patience 6) stopped while still under-fitting
(train accuracy 0.45; test macro-F1 0.22), so the budget was raised for both heads and the retrained model replaced
it. **Limitation:** that first run's test score had already been seen when the decision to retrain was made. Low training
accuracy was a separate reason, but the test set was not used only once for this scan type, so 0.433 is not a clean
one-look test result and may be somewhat optimistic. As for kidney CT, no difference between the heads was detected; with
one seed per head, this does not show that they perform the same. Squeezing 8 classes through 4 numbers is a likely limit for both heads.

PCOS ultrasound (Kaggle, 2 classes) — not a valid result. The download has 3,856 files but only 1,921 distinct
images: its `test` folder is a byte-for-byte copy of `train`, and 10 files are empty. After the group-aware split
(near-duplicate check works here: no cross-class pairs at any threshold) the model scored 1.000 accuracy, macro-F1 and
ROC-AUC on 579 test images, with validation already perfect after one epoch. The reason is a shortcut: image size alone
separates the classes (every "normal" image is one of 4 large sizes such as 984×848, every "PCOS" image one of 7 small
sizes such as 300×300; no size occurs in both), and several files are web thumbnails or WhatsApp photos. The score
measures image source, not PCOS. The model is kept for demonstration only and is labelled as a shortcut in the dashboard;
do not report it as performance.

## 10. Security, privacy and limitations

- Uploads are processed in memory, never written to disk; filenames and image content are not logged; responses carry
  `Cache-Control: no-store`. Validation is by magic bytes, size limit and full decode, with a pixel-count limit.
- CORS is restricted to configured origins. Error responses omit paths and stack traces. There is no authentication or
  rate limiting; do not expose the service publicly.
- The ovarian tumour (MMOTU) model was retrained after the first run's test score had been seen (§9g), so its test
  score is not a clean one-look result.
- ImageNet pretraining is a domain mismatch for CT; the public dataset is single-source and has no patient ids; softmax
  confidence is uncalibrated; Grad-CAM shows model-associated regions, not verified lesion locations.
- Before any real-world use: external validation, representative multi-site data, bias/subgroup analysis, calibration,
  prospective clinical evaluation and regulatory review.
- The quantum part is a classical simulation; the 4→3 head it replaces is tiny, so parameter-efficiency claims must be
  measured (`parameter_shapes.csv`, `count_parameters`) and not assumed.

## 11. Troubleshooting

| Symptom | Fix |
|---|---|
| `/health` → `model_ready:false` | train a model or set `QML_CHECKPOINT_PATH`; read `detail` |
| Dashboard says "Backend offline" | start uvicorn; check `VITE_API_BASE_URL` and `QML_CORS_ORIGINS` |
| Checkpoint refused: class order | it was trained with a different label order; retrain |
| `lightning.qubit` unavailable | `--quantum-device default.qubit` (slower for deep/large circuits) |
| Very slow first start on Windows | first import of torch/PennyLane can take a minute (antivirus scanning) |
| `BatchNorm` error with batch of 1 | training uses `drop_last`; need ≥ 2 training images |
