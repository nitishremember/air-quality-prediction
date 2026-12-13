# Air Quality Prediction using Python, Machine Learning and Streamlit

A beginner-friendly end-to-end project that trains a Random Forest regression model to estimate PM2.5 concentration from pollutant and weather readings, then displays an indicative category in a Streamlit dashboard.

## Project files
- `app.py` — Streamlit dashboard and model training/prediction code
- `air_quality_sample.csv` — illustrative synthetic dataset
- `requirements.txt` — Python dependencies

## Important data note
The included CSV is **synthetic demonstration data**, not actual Delhi/CPCB monitoring data. Model metrics are therefore only for demonstrating the ML workflow. For research or public deployment, replace it with quality-controlled observations from a trusted source and retrain/evaluate the model. The displayed PM2.5 category bands are indicative and are **not an official CPCB AQI calculation**.

## Run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```
Open the local URL printed in the terminal (usually http://localhost:8501).

## Upload to GitHub
1. Sign in at https://github.com and create a **Public** repository named `air-quality-prediction`.
2. Extract this ZIP file.
3. In the repository, choose **Add file → Upload files**.
4. Upload `app.py`, `air_quality_sample.csv`, `requirements.txt`, and `README.md`; commit the changes.

## Deploy on Streamlit Community Cloud
1. Visit https://share.streamlit.io/ and sign in with GitHub.
2. Select **Create app** and choose your repository and branch (`main`).
3. Set the main file path to `app.py`.
4. Select **Deploy**. Streamlit installs packages from `requirements.txt`.
5. Share the generated app URL.

## Features
- Random Forest Regression
- PM2.5 prediction from PM10, NO2, SO2, CO, O3 and weather inputs
- Indicative PM2.5 category
- MAE, RMSE and R² evaluation metrics
- Dataset preview and distribution chart

## Suggested improvements
- Replace synthetic data with real station-level data
- Add date/time and location features
- Use chronological train/test split for time-series forecasting
- Compare Random Forest, Gradient Boosting and other models
- Calculate official AQI using the applicable regulatory method and all required pollutant sub-indices
