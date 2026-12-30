# StockScribe AI

> **Local setup** — Serialized model files are excluded. After installing dependencies, run `python train.py` from the project root before starting the Python application.

**Handwritten warehouse inventory → structured, human-verified records.**

StockScribe AI is an applied machine-learning portfolio project for small warehouses, stockrooms, campus stores, and retailers that still collect physical inventory counts on paper. Rather than manually retyping every count, an operator scans an aligned count sheet, the model recognizes the handwritten digits, and the operator verifies or corrects the predictions before saving inventory rows.

This is a working MVP and benchmark study, **not** a production-validated warehouse OCR service.

## Try it in seconds

Open **`StockScribe-AI-Demo.html`** in Chrome, Edge, or Firefox. No Python or API key is needed. Click **Try sample sheet**, inspect the predictions and confidence, correct the values if necessary, check the acknowledgement, then save and export.

The browser demo runs the actual exported SVM and its calibration model in JavaScript. The supplied sample has exact Python-preprocessed features; arbitrary scans and drawings use browser image resampling, which can differ slightly. Confirmed records are stored in the browser's local storage when available. If the browser disallows storage for local files, records last for the session.

## Run the full project

Python 3.12 recommended; tested using scikit-learn 1.8.0.

### Windows (PowerShell or Command Prompt)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe start.py
```

### Linux / macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python start.py
```

Open **http://127.0.0.1:8000** if your browser does not open automatically.
The trained model is included; you do not need to retrain before using it. After dependencies are installed, inference works offline. A GPU is not required.

Alternative: `uvicorn stocks.app:app --host 127.0.0.1 --port 8000`.
Interactive API docs: http://127.0.0.1:8000/docs.

## Operator workflow

1. Download the blank template. Each of its three rows has four SKU boxes and three count boxes.
2. Write one numeral per box; use leading zeroes (e.g., SKU **0421**, count **008**). Make a straight, cropped scan of the entire template, or use digital handwriting.
3. Analyze: the ML model extracts digits and exposes three ranked alternatives per digit.
4. Inspect the source, edit readings, acknowledge the review and save. Duplicate/zero SKUs and invalid or missing values must be fixed.
5. Export verified records as CSV. The audit stores original predictions, confidence, corrections and timestamps.

The supplied sample is intentionally a challenging sheet with at least one flagged mistake so the human-review workflow is meaningful. The sample is illustrative, not a random estimate of performance. Sample image and its correct labels: `artifacts/sample-sheet.png` and `artifacts/sample-truth.json`.

## ML architecture

```text
Paper form / drawn digit cells
              |
              v
 Fixed geometry + image validation
              |
              v
 Grayscale -> foreground detection -> bounding box
              |
              v
 Centered 32x32 canvas -> 8x8 density features (64)
              |
              v
 Trained multiclass RBF support vector machine
              |
              v
 Independent calibration split -> multinomial score mapping
              |
              v
 Top 3 classes + per-digit confidence + row rules
              |
              v
 Human confirmation -> SQLite audit -> CSV
```

The model compares a majority-class baseline, logistic regression and an RBF SVM. The RBF SVM uses a nonlinear decision boundary and one-vs-one multiclass classification. A separate logistic regression model learns a probability mapping from SVM's one-vs-rest decision scores. The row confidence is the **minimum calibrated top-class digit score** across seven cells, not a probability that the entire row is correct.

Blank cells abstain rather than forcing a numeral. Any cell below the selected threshold, blank cell, invalid zero SKU or duplicate SKU triggers attention. All rows require human verification, flagged or not.

## Dataset and evaluation

The real isolated-digit dataset is the UCI Optical Recognition of Handwritten Digits dataset exposed by [scikit-learn's load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). It contains 1,797 8×8 grayscale handwritten-digit samples and ten classes. It does not contain warehouse images.

- Stratified train/validation/calibration/test split: **1,078 / 269 / 180 / 270** original images.
- Rotation, translation, noise and blur augmentation is applied **after the split**, avoiding original-sample leakage.
- 6,468 training images after augmentation (original plus five transforms per training image).
- Model selection uses mixed clean and augmented validation examples. The test split is not used for fitting or selection.
- Calibration is fitted to the calibration split; the 70% confidence threshold is chosen from a calibration-set coverage/accuracy heuristic. That same split is used to fit the probability mapping, so its diagnostic threshold results are not an independent test.
- The stress set contains original test images plus two transformations per image. The synthetic sheet test uses only held-out real digit crops. Resampled source images are not independent observations.

### Actual results (seed 42)

| Model | Validation accuracy | Validation macro-F1 |
| --- | ---: | ---: |
| Majority class | 10.04% | 1.82% |
| Logistic regression | 94.98% | 95.00% |
| RBF SVM | **98.88%** | **98.86%** |

| Final evaluation | Measured result |
| --- | ---: |
| Held-out digit accuracy (270 images) | **97.04%** |
| Held-out macro-F1 | 97.03% |
| Stress-test digit accuracy (810 clean + transformed examples) | **96.30%** |
| Held-out digit coverage at 0.70 | 95.93% |
| Accuracy among threshold-accepted held-out digits | 98.46% |
| Complete row exact match (180 rows, 60 simulated sheets) | **81.67%** |
| Simulated rows flagged | 22.22% |
| Unflagged simulated rows | 140 |
| Exact match on unflagged simulated rows | 89.29% |

The full metrics, confusion matrices, threshold tradeoffs and provenance are in `artifacts/metrics.json`. **Individual digit accuracy cannot be called warehouse-row accuracy.** The lower exact-row result illustrates error compounding when extracting multiple digits and explains why mandatory review matters.

## Reproduce the experiment

```bash
python train.py
python export_demo.py
python -m unittest discover -s tests -v
PYTHONPATH=. python tests/test_browser_model.py  # optional, requires Node.js
```

The split and augmentation are fixed via seeds. Slight numerical variation is possible across platform/library versions. Only `train.py` writes training artifacts. The UI serves the frozen model.

## API

| Method/path | Purpose |
| --- | --- |
| GET /api/health | Model readiness |
| GET /api/metrics | Measured experiment results |
| GET /api/template | Download aligned form |
| POST /api/sample | Analyze provided test scan |
| POST /api/scan | Decode an uploaded form (base64 JSON) |
| POST /api/draw | Recognize 3 × 7 separate cell images |
| POST /api/confirm | Validate corrected values and commit all records |
| GET /api/history | Return latest records plus totals |
| GET /api/export | Download all verified records as CSV |

The backend checks images, row count and field types; uses parameterized SQLite statements and atomic confirmation. A repeat confirmation returns HTTP 409. Inventory data are local; raw scans are not written to the database. The local demo does not implement accounts, authentication, encrypted storage, retention policy, or multi-tenant access. Do not expose it to the public Internet without those controls.

## Repository map

```
StockScribe-AI/
  StockScribe-AI-Demo.html    Standalone demo with trained weights
  start.py                    Local dashboard launcher
  train.py                    Reproducible modeling and evaluation
  export_demo.py              Python -> JavaScript weight export
  stocks/
    vision.py                 Image pipeline and inference
    app.py                    FastAPI / SQLite / validation
  web/
    index.html                Dashboard views
    style.css                 Responsive layout
    app.js                    UI and review workflow
    offline.js                Browser inference and local storage
  artifacts/
    model.joblib              Fitted model + calibrator
    metrics.json              Actual benchmark results
    blank-template.png        Printable fixed form
    sample-sheet.png          Simulated sheet using held-out real digit images
    sample-truth.json         Ground truth for supplied sample
  tests/
    test_project.py           Nine automated ML/API tests
    test_browser_model.py     Python/JS inference parity test
    browser_smoke.py          Optional Playwright test
  docs/
    PROJECT_GUIDE.md          Interview and engineering notes
  Dockerfile
  .github/workflows/ci.yml
```

## Test status

- Nine Python unit/integration tests: passed (including upload, blank input, validation, confirmation, duplicate prevention, persistence and audit export).
- JavaScript syntax checks: passed.
- Python/JavaScript classifier parity on all 270 clean held-out examples: 270/270 matching labels, maximum score deviation approximately 3.32e-9.
- Full visual browser automation: **not executed** in the build environment because Chromium's executable was unavailable. An optional browser smoke test is included. To run it locally, install Playwright and Chromium, start the server on port 8765, and execute `python tests/browser_smoke.py`.

## What to improve for real deployment

Collect consented, labeled scans from actual operators, split by writer/site, measure character and row-level errors, study drift and correction patterns, evaluate a CNN with higher-resolution digit data, add perspective correction and template detection, map raw SKUs to an actual inventory catalog, define production review/slas, add monitoring/auth and integrate with the warehouse management system. Evaluate time saved in a field pilot rather than estimating benefits without evidence.

**Privacy:** no cloud inference and no raw scan persistence in this prototype. Check data governance requirements before collecting real forms.

## GitHub-ready

Create a new repo called `stockscribe-ai`, copy this directory's contents into it and commit. Include your own demo recording and discuss the source code, experiment design, and limitations honestly. The project is designed as a starting point for learning and portfolio presentation; no hiring outcome is guaranteed. Add a code license appropriate to your intended distribution before public release.

