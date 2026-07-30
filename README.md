# Smart Crop Disease & Yield Prediction
### AI-Based Decision Support System for Farmers — Module 1: Crop Disease Detection

This is the first fully implemented module of the 4-module project. It trains
and serves four models (CNN, MobileNetV2, EfficientNetB0, ResNet50) on your
own Kaggle PlantVillage-style dataset, and exposes them through a Streamlit
app matching the original UI spec.

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## 2. Add your dataset

Download your Kaggle dataset (e.g. PlantVillage) and arrange it as an
ImageFolder — one sub-folder per class:

```
datasets/disease_dataset/
├── Tomato___Early_blight/
│   ├── img1.jpg
│   └── ...
├── Tomato___Late_blight/
├── Tomato___healthy/
├── Potato___Early_blight/
├── Potato___Late_blight/
├── Potato___healthy/
└── ... (one folder per class in your dataset)
```

> If your Kaggle download already has a `train/` folder with class
> sub-folders inside it, either point `DATASET_DIR` in `src/config.py`
> at that folder directly, or copy its class sub-folders into
> `datasets/disease_dataset/`.

## 3. Train the models

Train all four models:
```bash
python -m src.train_disease_model
```

Or train just one (useful while iterating):
```bash
python -m src.train_disease_model --model MobileNetV2
```

Each model trains in two phases — head-only training with the backbone
frozen, then fine-tuning the top backbone layers at a low learning rate.
Best checkpoints (by validation accuracy) are saved to `models/`.

## 4. Evaluate

```bash
python -m src.evaluate --model all
```

Produces, per model, in `reports/`:
- `<model>_classification_report.txt` — accuracy, precision, recall, F1 per class
- `<model>_confusion_matrix.png`

## 5. Run the app

```bash
streamlit run app.py
```

Navigate to **🌿 Crop Disease Detection** in the sidebar, upload a leaf image,
pick a model, and click **Predict** to see the disease name, confidence
score, recommended treatment, and prevention tips.

## Project structure

```
Smart-Crop-Disease-Yield-Prediction/
├── app.py                       # Streamlit entry point + theme
├── requirements.txt
├── pages/
│   └── 1_🌿_Crop_Disease.py     # Module 1 UI
├── src/
│   ├── config.py                # paths, image size, model registry
│   ├── data_preprocessing.py    # builds train/val/test tf.data pipelines
│   ├── model_builders.py        # CNN / MobileNetV2 / EfficientNetB0 / ResNet50
│   ├── train_disease_model.py   # training loop (head + fine-tune)
│   ├── evaluate.py               # classification report + confusion matrix
│   └── treatment_dict.py        # disease -> treatment/prevention lookup
├── utils/
│   └── predict.py                # cached model loading + single-image inference
├── models/                       # trained .keras checkpoints land here
├── reports/                      # evaluation outputs land here
├── logs/                         # training history (for later dashboard charts)
└── datasets/
    └── disease_dataset/          # <- put your Kaggle dataset here
```

---

## Module 2 — Crop Yield Prediction

Trains and serves 4 regressors — **XGBoost, CatBoost, LightGBM, Random
Forest** — on your Kaggle crop-yield CSV, with a matching Streamlit form UI.

### 1. Add your dataset
Place your Kaggle crop-yield CSV at:
```
datasets/crop_yield.csv
```
(or edit `YIELD_CSV_PATH` in `src/config.py` to point at your actual filename).

The pipeline auto-detects your columns:
- **Target column**: set in `config.YIELD_TARGET_COLUMN` (defaults to `"Yield"`,
  also tries common aliases like `Production`, `Yield_kg_per_hectare`).
- **Categorical / numeric columns**: `config.YIELD_CATEGORICAL_COLUMNS` and
  `config.YIELD_NUMERIC_COLUMNS` list common names (Crop, State, Season,
  Soil_Type, Rainfall, Temperature, Humidity, N/P/K, etc.). Any column in
  your CSV that isn't in these lists is still auto-included (numeric →
  scaled, text → one-hot encoded), so it works even if your column names
  differ from the defaults.

### 2. Train
```bash
python -m src.train_yield_model            # all 4 models
python -m src.train_yield_model --model XGBoost   # just one
```
Saves each trained model to `models/` and a shared `models/yield_preprocessor.pkl`
(the fitted scaler + one-hot encoder — needed at prediction time).

### 3. Evaluate / compare
```bash
python -m src.evaluate_yield
```
Produces in `reports/`:
- `yield_model_comparison.csv` / `.png` — RMSE, MAE, MSE, R² per model
- `<model>_actual_vs_predicted.png` — scatter plot per model

### 4. Run the app
```bash
streamlit run app.py
```
Open **🌾 Crop Yield Prediction** in the sidebar. Dropdowns for categorical
fields (Crop, Season, Soil Type, etc.) are populated directly from the
categories seen in your training data, so they always match your real
dataset. Pick a model and click **Predict Yield** to see the expected yield
and that model's R² score as a confidence indicator.

### Module 2 files
```
src/yield_preprocessing.py   # CSV loading, column auto-detection, encoding/scaling
src/yield_models.py          # XGBoost / CatBoost / LightGBM / Random Forest builders
src/train_yield_model.py     # training loop + metrics
src/evaluate_yield.py        # comparison table + plots
utils/predict_yield.py       # cached model/preprocessor loading + inference
pages/2_🌾_Yield_Prediction.py  # Module 2 UI
```

---

## Module 3 — Fertilizer Recommendation

Trains and serves 4 classifiers — **Random Forest, XGBoost, SVM, KNN** —
on your Kaggle fertilizer-recommendation CSV, with a matching Streamlit
form UI that shows a recommended fertilizer plus an alternative suggestion.

### 1. Add your dataset
Place your Kaggle CSV at:
```
datasets/fertilizer.csv
```
(or edit `FERTILIZER_CSV_PATH` in `src/config.py`).

Column auto-detection works the same way as Module 2:
- **Target column**: `config.FERTILIZER_TARGET_COLUMN` (defaults to
  `"Fertilizer Name"`, also tries `Fertilizer_Name`, `Fertilizer`).
- **Categorical / numeric columns**: `config.FERTILIZER_CATEGORICAL_COLUMNS`
  and `config.FERTILIZER_NUMERIC_COLUMNS` cover common names (Crop Type,
  Soil Type, Temperature, Humidity, Moisture, Nitrogen, Phosphorous,
  Potassium, pH). Anything else in your CSV is auto-included too.

### 2. Train
```bash
python -m src.train_fertilizer_model            # all 4 models
python -m src.train_fertilizer_model --model SVM   # just one
```
Saves each trained model to `models/`, plus a shared
`models/fertilizer_preprocessor.pkl` and `models/fertilizer_label_encoder.pkl`.

### 3. Evaluate / compare
```bash
python -m src.evaluate_fertilizer
```
Produces in `reports/`:
- `fertilizer_model_comparison.csv` / `.png` — Accuracy, Precision, Recall, F1 per model
- `fert_<model>_confusion_matrix.png`

### 4. Run the app
```bash
streamlit run app.py
```
Open **🧪 Fertilizer Recommendation** in the sidebar. Dropdowns are
populated from your training data's actual categories. Pick a model and
click **Recommend** to see the recommended fertilizer, its confidence, an
alternative suggestion, and the model's test-set accuracy.

### Module 3 files
```
src/fertilizer_preprocessing.py   # CSV loading, column auto-detection, encoding/scaling
src/fertilizer_models.py          # Random Forest / XGBoost / SVM / KNN builders
src/train_fertilizer_model.py     # training loop + metrics
src/evaluate_fertilizer.py        # comparison table + confusion matrices
utils/predict_fertilizer.py       # cached model/preprocessor loading + inference
pages/3_🧪_Fertilizer.py           # Module 3 UI
```

---

## Module 4 — Weather-Based Farming Recommendation

Trains and serves 3 classifiers — **LightGBM, Random Forest, XGBoost** —
on weather data, with a matching Streamlit form UI.

### 1. Add your dataset
Place your CSV at:
```
datasets/weather.csv
```
(or edit `WEATHER_CSV_PATH` in `src/config.py`).

Kaggle rarely ships a ready-made "farming action" label for weather data,
so this module supports two workflows — both tested and working:

- **You already have a labeled action column** (e.g. "Irrigate Today",
  "Avoid Spraying", "Avoid Irrigation"): set `WEATHER_TARGET_COLUMN` in
  `src/config.py` to that column's name, and leave `WEATHER_USE_RULE_LABELS = False`.
- **Your CSV is plain weather data with no action column**: set
  `WEATHER_USE_RULE_LABELS = True` in `src/config.py`. The pipeline then
  auto-generates labels from Rainfall/Humidity (e.g. rainfall > 70 →
  "Avoid Irrigation", humidity > 80 → "High Disease Risk - Avoid Spraying")
  so you can still train and demo the module immediately.

### 2. Train
```bash
python -m src.train_weather_model            # all 3 models
python -m src.train_weather_model --model XGBoost   # just one
```
Saves each trained model to `models/`, plus a shared
`models/weather_preprocessor.pkl` and `models/weather_label_encoder.pkl`.

### 3. Evaluate / compare
```bash
python -m src.evaluate_weather
```
Produces in `reports/`:
- `weather_model_comparison.csv` / `.png` — Accuracy, Precision, Recall, F1 per model
- `weather_<model>_confusion_matrix.png`

### 4. Run the app
```bash
streamlit run app.py
```
Open **☁️ Weather Recommendation** in the sidebar. Enter Temperature,
Humidity, Rainfall, Wind Speed, Pressure, and Season, pick a model, and
click **Predict** to see the recommended action and its confidence.

### Module 4 files
```
src/weather_preprocessing.py   # CSV loading, rule-based label fallback, encoding/scaling
src/weather_models.py          # LightGBM / Random Forest / XGBoost builders
src/train_weather_model.py     # training loop + metrics
src/evaluate_weather.py        # comparison table + confusion matrices
utils/predict_weather.py       # cached model/preprocessor loading + inference
pages/4_☁️_Weather.py            # Module 4 UI
```

---

## 📊 Dashboard

Aggregates evaluation results from all four modules into one page — KPI
cards (best model + score per module), a per-module comparison table, a
bar chart of every model's primary metric, and each module's saved
comparison chart image (if you've run its `evaluate_*` script).

No extra training step needed — it just reads whatever `reports/*_model_metrics.json`
files already exist. Any module you haven't trained/evaluated yet shows
"Not trained yet" instead of erroring out, so you can build modules
incrementally and the Dashboard stays useful the whole time.

```bash
streamlit run app.py
```
Open **📊 Dashboard** in the sidebar.

### Dashboard files
```
utils/dashboard_data.py     # reads reports/*_model_metrics.json across all 4 modules
pages/5_📊_Dashboard.py       # Dashboard UI
```

Note: `src/evaluate.py` (Module 1) now also saves `reports/disease_model_metrics.json`
(accuracy/precision/recall/F1 per model) in addition to its classification
reports and confusion matrices, so the Dashboard can read it the same way
as the other three modules.

---

## 📄 Download Report

Every module's prediction page now has **Download Report (PDF)** and
**Download (CSV)** buttons that appear right after a successful prediction.
The Dashboard page also has a **Download Dashboard Report (PDF)** button
summarizing every module's best model and score.

- The **PDF** includes the module name, model used, all input values, the
  prediction/recommendation, and (for Disease Detection) the uploaded leaf
  image.
- The **CSV** has the same data in a simple key-value format for
  spreadsheets or record-keeping.

No extra setup needed — it's built from `reportlab` (already in
`requirements.txt`) and generates the file on the fly when you click the
button, entirely in-memory (nothing is saved to disk on the server).

### Report files
```
utils/report_generator.py   # generate_prediction_pdf / generate_prediction_csv / generate_dashboard_pdf
```

---

## All 4 modules + Dashboard + Download Report are now complete ✅

| Module | Models | Status |
|---|---|---|
| 🌿 Crop Disease Detection | CNN, MobileNetV2, EfficientNetB0, ResNet50 | Done |
| 🌾 Crop Yield Prediction | XGBoost, CatBoost, LightGBM, Random Forest | Done |
| 🧪 Fertilizer Recommendation | Random Forest, XGBoost, SVM, KNN | Done |
| ☁️ Weather Recommendation | LightGBM, Random Forest, XGBoost | Done |
| 📊 Dashboard | — (aggregates all above) | Done |
| 📄 Download Report | PDF + CSV, per-module and dashboard-wide | Done |

Every module's training/evaluation pipeline, the Dashboard, and the
Download Report buttons have all been smoke-tested end-to-end — including
actually running each Streamlit page headlessly and verifying the
generated PDFs open correctly — before delivery.

Remaining optional extras from the original UI spec, if you'd like them
next: an **About** page, Dark/Light mode toggle, Prediction History, and
a side-by-side Model Comparison page.
