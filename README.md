# MP213 - Bakery Bread Sales (Kochi)

**Group:** G154  **Problem:** MP213  **Course:** SCSE3040 MLOps  **Faculty:** Ravi Pratap  **Batch:** 65

| Enrolment no. | Name |
|---|---|
| S24CSEU2463 | Ishitabora |
| S24CSEU2465 | JatinDhaked |
| S24CSEU2426 | ArpitSehrawat |
| S24CSEU2430 | Yashupadhyay |

Predicts `loaves_sold` per outlet per day for the Kochi Bakers' Guild (regression, MAE).

## Data pipeline

```
data/raw/*.csv  --DVC-->  7 data checks  -->  cleaning  -->  data/processed/clean_train.csv
```

- `src/bakery/checks.py` - the seven data checks (leak, unit mix-up, sentinel, duplicates, stuck sensor, target typos, spelling).
- `src/bakery/clean.py` - fixes every problem the checks find.
- `src/bakery/run_data_checks.py` - runs checks, prints findings, writes the cleaned file.
- `params.yaml` - paths and thresholds.

## Run

```
pip install -r requirements.txt
dvc pull                                   # fetch data/raw/train.csv and later.csv
PYTHONPATH=src python -m bakery.run_data_checks
PYTHONPATH=src python -m pytest tests -q
```

Never open or re-save `data/raw/train.csv` in Excel: its hash would change.

## Part 2: Model Training, Tracking, and Drift Monitoring

- `src/bakery/train.py` - Cleans training data, tracks candidate models in MLflow (`sqlite:///mlflow.db`) with `data_sha256`, registers the best candidate as version 1, and sets the `@champion` alias.
- `src/bakery/monitor.py` - Computes 10-bin PSI drift per numeric column (`shelf_hours` drifted most), evaluates subgroup MAE across outlets, retrains v2 on clean train + first 70% of `later.csv`, evaluates the >= 12% promotion threshold on the last 30% check set (promoted to `@champion`), and outputs `predictions/holdout_predictions.csv`.
- `tests/test_model.py` - Self-contained unit tests for pipeline fitting/inference, unseen category handling, PSI calculation, promotion decision rule, and holdout prediction formatting without needing raw CSVs.

## Part 3: Service Deployment, Containerization, and CI/CD

- `app/main.py` - FastAPI prediction service with `GET /health` and `POST /predict`. Implements Pydantic validation rules (`shelf_hours <= 25`, `temp_c >= 2.5`), loads `models/model.joblib`, and outputs structured JSON logs to stdout for each inference request.
- `Dockerfile` & `.dockerignore` - Container definition using `python:3.12-slim` targeting image `mp213-api:1.0`, exposing port `8000`.
- `k8s/deployment.yaml` & `k8s/service.yaml` - Kubernetes manifests specifying Deployment `mp213-api` (3 replicas, port 8000, readiness and liveness probes on `/health`) and Service `mp213-svc` (port 80 forwarding to 8000).
- `.github/workflows/ci.yml` - GitHub Actions CI workflow executing pytest on Python 3.12 on push and pull requests.
- `tests/test_api.py` - Unit tests with FastAPI `TestClient` verifying health probe, valid predictions, and rejection of invalid payloads (`422`).

