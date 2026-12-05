# Student Support Prediction

An end-to-end Python and Streamlit implementation of the Student Support Prediction n8n workflow. The app trains four classifiers, compares them against a majority baseline, optionally tunes and builds ensembles, and saves a model for later scoring.

## Run in VS Code

1. Extract the ZIP and open the `StudentSupportML` folder in VS Code.
2. Install Python 3.12 and create a virtual environment with `python -m venv .venv`. On Windows, `py -3.12 -m venv .venv` also works.
3. Use **Python: Select Interpreter** to select the environment in VS Code. Activate it in your terminal with `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux.
4. Run:

   ```bash
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
   ```

5. Open the local URL printed in the terminal. Choose **Synthetic demo** and click **Train and save champion**. Check **Always run tuning and ensembles** to walk through that branch.
6. Open **Score a student**, enter attendance and quiz score, and optionally enter assignment completion. The **Prediction history** page shows logged outputs across restarts.

## CSV format

```csv
student_id,attendance_pct,assignment_pct,quiz_score,needs_support
S001,83,90,72,No
S002,58,,47,Yes
```

Use enough labeled examples from both classes for all three splits and cross-validation. `student_id` is optional and used only to remove repeated student records. Labels accept Yes/No, Y/N, True/False and 1/0. Scores are numeric from 0 to 100. Out-of-range values are clipped and missing feature values are imputed. Additional columns are excluded from training.

## Code map

| Order | Python module | Responsibility |
|---|---|---|
| 1 | `step01_ingest.py` | Parse CSV and check headers |
| 2 | `step02_eda.py` | Profile data, outliers, class balance and correlations |
| 3 | `step03_clean.py` | Deduplicate, encode labels and clean scores |
| 4 | `step04_algorithms.py` | Define four classifier families and a majority baseline |
| 5 | `step05_split_preprocess.py` | Stratify the splits and define median imputation and scaling |
| 6 | `step06_train.py` | Train baseline and default models |
| 7 | `step07_validate.py` | Calculate holdout metrics, stratified CV and generalization gap |
| 8 | `step08_tune.py` | Run grid search when requested or when base validation misses the target |
| 9 | `step09_ensembles.py` | Fit soft voting, out-of-fold stacking and bagged trees |
| 10 | `step10_test.py` | Select by validation, refit on train + validation, and evaluate on test |
| 11 | `step11_registry.py` | Store versions and prediction history in SQLite |
| 12 | `step12_predict.py` | Score one student using the saved pipeline |
| 13 | `step13_report.py` | Render EDA, leaderboard, test metrics and confusion matrix |

`pipeline.py` orchestrates the ML stages. `app.py` connects the pipeline, SQLite registry, report and prediction screens. The modules live in `student_ml/` and run together through the app. Each preprocessing pipeline fits independently inside its cross-validation fold. The final test score reports whether the target was achieved after selection.

Python uses scikit-learn implementations of the n8n model families. Exact coefficients, search grids and splits can differ from the JavaScript workflow. Prediction history stores timestamps, model versions and outputs. A fitted KNN model, including when used in an ensemble, retains transformed training features. Keep the registry private when using actual student data. Score estimates are for educator review.

## Deploy with Docker

```bash
docker build -t student-support-ml .
docker volume create student-support-data
docker run --rm -p 8501:8501 -v student-support-data:/data student-support-ml
```

Open `http://localhost:8501`. The mounted volume persists the registry and prediction history. Without Docker the default database is `artifacts/student_support.sqlite3`, and `STUDENT_ML_DB` can point to another writable path. The app uses a shared champion and shared history per database, so use a private deployment for institutional data. The bundled dataset is synthetic and intended for demonstration.
