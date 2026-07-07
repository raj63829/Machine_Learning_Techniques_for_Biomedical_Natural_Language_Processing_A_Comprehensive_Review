# BioMedNLP — Biomedical NLP Disease Prediction System
### B.Tech / MCA Final Year Project · Django + Scikit-Learn

---

## Quick Start

```bash
# 1. Create & activate virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Apply database migrations
python manage.py migrate

# 4. (Optional) Load 1000 patient records from CSV
python manage.py load_patients --limit 1000

# 5. Start the development server
python manage.py runserver
```

Then open **http://127.0.0.1:8000** in your browser.

---

## First Run Workflow

1. **Dashboard** — overview of the dataset stats.
2. **Train Models** (`/train/`) — click "Start Training". Takes ~60 s.
3. **Compare Models** (`/compare/`) — grouped bar + line charts.
4. **Model Detail** (`/model/<name>/`) — confusion matrix + per-class report.
5. **Data Explorer** (`/visualize/`) — pie, bar, histogram, clinical metrics.
6. **Predict Disease** (`/predict/`) — enter patient vitals and symptoms.
7. **Prediction Log** (`/history/`) — all saved predictions.

---

## Project Structure

```
BiomedicalNLP/
├── BiomedicalNLP/          # Django project settings
│   ├── settings.py
│   └── urls.py
├── core/                   # Main application
│   ├── models.py           # Patient, PredictionRecord, ModelTrainingResult
│   ├── views.py            # All views
│   ├── ml_engine.py        # ML training, evaluation, chart generation
│   ├── urls.py
│   └── management/
│       └── commands/
│           └── load_patients.py
├── templates/core/         # HTML templates
│   ├── base.html
│   ├── dashboard.html
│   ├── train_models.html
│   ├── model_detail.html
│   ├── model_comparison.html
│   ├── data_visualization.html
│   ├── predict.html
│   ├── prediction_history.html
│   └── patients.html
├── ml_models/              # Saved .pkl artefacts (created after training)
├── Biomedical_NLP_EHR_Dataset_50000.csv
├── manage.py
└── requirements.txt
```

---

## ML Models Trained

| Model | Algorithm | Notes |
|---|---|---|
| Random Forest | 200 trees, max_depth 20 | Best all-round for this dataset |
| Gradient Boosting | 150 estimators, lr 0.1 | Typically highest accuracy |
| SVM (Linear) | LinearSVC + calibration | Fast inference, high-dim text |

Features used: `age`, `blood_pressure`, `glucose`, `cholesterol`, `gender`, `smoking` + TF-IDF (500 bigram features from symptoms + diagnosis text).

---

## Technologies

- **Django 4.2** — web framework
- **Scikit-Learn** — ML models (RF, GBM, SVM)
- **Pandas / NumPy** — data manipulation
- **Matplotlib / Seaborn** — chart generation (server-side PNG → base64)
- **SQLite** — default DB (swap for MySQL in production)

---

## Notes

- This is a **research demo** — not a medical diagnostic tool.
- Dataset: `Biomedical_NLP_EHR_Dataset_50000.csv` (50,000 synthetic EHR records).
- For MySQL: update `DATABASES` in `settings.py` and install `mysqlclient`.
