# Student Performance Predictor (Streamlit)

This app loads a previously trained Linear Regression model and its StandardScaler (saved as joblib files) to predict a student's **Performance Index**.

## Artifacts

- `linear_regression_model.joblib`
- `scaler.joblib`

These must be present in the project root (already saved from your notebook).

## Features Used

| Feature | Description | Encoding |
|---------|-------------|----------|
| Hours Studied | Daily study hours | float |
| Extracurricular Activities | Participation indicator | Yes->1 / No->0 |
| Previous Scores | Prior score (0-100) | float/int |
| Sleep Hours | Average daily sleep hours | float/int |
| Sample Question Papers Practiced | Count practiced | int |

## Installation

Create / activate a virtual environment (optional) and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run streamlit_app.py
```

Then open the URL shown in the terminal (usually <http://localhost:8501>).

## Usage

1. Single Prediction tab: enter feature values manually, click Predict.
2. Batch Prediction tab: upload a CSV with EXACT columns:

```text
Hours Studied,Extracurricular Activities,Previous Scores,Sleep Hours,Sample Question Papers Practiced
```

Extracurricular Activities can be either `Yes/No` or encoded `1/0`.

1. Model Info tab: inspect coefficients and intercept.

## Output

- Single prediction displays the predicted Performance Index.
- Batch prediction returns a downloadable CSV with an added `Predicted Performance Index` column.

## Notes

- All inputs are scaled internally using the saved `StandardScaler` before prediction.
- Coefficients correspond to standardized feature space.

## Troubleshooting

- Missing artifact error: ensure joblib files exist and were saved from the notebook.
- Column mismatch: verify header names and spelling.

Enjoy exploring model behavior interactively! 🎓
