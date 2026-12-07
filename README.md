# E-Commerce Profitability Decision-Support App

An interactive Streamlit application for analyzing e-commerce order profitability, diagnosing margin drivers (discounts, returns, delivery delays, and channel/category mix), running non-double-counting what-if scenarios, and performing goal-seeking analysis.

## Python Version & Environment

- **Tested Local Python**: `3.12` (`3.12.16`)
- **Recommended Cloud Runtime**: Python `3.12` (compatible with `3.11`, `3.12`, or `3.13`)
- **Dependencies**: `streamlit`, `pandas`, `numpy`, `plotly` (listed in `requirements.txt`)

## Run Locally

1. Create and activate a project virtual environment (Python 3.11–3.13):
   ```bash
   python3.12 -m venv .venv
   ```
2. Install dependencies using the virtual environment's Python interpreter:
   ```bash
   .venv/bin/python -m pip install -r requirements.txt
   ```
   *(On Windows: `.venv\Scripts\python.exe -m pip install -r requirements.txt`)*
3. Launch the Streamlit app:
   ```bash
   .venv/bin/python -m streamlit run app.py
   ```
4. Open the local URL shown in the terminal and upload a compatible orders CSV file via the sidebar uploader.

## Privacy & Data Handling

- Uploaded CSV files are processed strictly in server memory per user session.
- No uploaded data or derived results are written to disk, logged, transmitted externally, or shared across sessions.
- Removing or replacing the uploaded file clears the associated session state.
- **Notice**: Do not upload confidential or personal data to public classroom deployments.

## Deploy to Streamlit Community Cloud

1. Push `app.py`, `analytics.py`, `requirements.txt`, `README.md`, and `.gitignore` to GitHub (do **not** commit `orders.csv` or `.venv/`).
2. In Streamlit Community Cloud, select the repository and `main` branch, set `app.py` as the main file path, and select **Python 3.12** in Advanced Settings.
3. Deploy and upload your CSV directly through the web interface.
