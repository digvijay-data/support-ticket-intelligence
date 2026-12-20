# Deploying the live demo (Streamlit Community Cloud, free)

1. Push this repo to GitHub (public).
2. Go to <https://share.streamlit.io>, sign in with GitHub and click **Create app → Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `digvijay-data/support-ticket-intelligence`
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`
   - **App URL:** `support-ticket-intelligence` (so the link in the README works:
     `https://support-ticket-intelligence.streamlit.app`)
4. **Advanced settings → Python version: 3.12** (scikit-learn 1.10 needs Python 3.12+).
5. Optional, **Secrets:** paste the contents of `.streamlit/secrets.toml.example` with a real
   `ANTHROPIC_API_KEY` to turn on the Claude agent brief. Without it the demo runs in offline mode.
6. Click **Deploy**. The first start installs packages and trains the models (about 1–2 minutes);
   later visits are instant.

Notes
- `requirements.txt` at the repo root is what Streamlit Cloud installs.
- Trained models are not committed (`models/` is git-ignored); the app trains them from
  `data/tickets.csv` on first start, so the demo always matches the code.
- If you use a different app URL, update the "Live demo" badge at the top of `README.md`.

## Other options

- **Docker** (any VPS, Render, Railway, Azure Container Apps): `docker build -t ticket-intel . && docker run -p 8501:8501 ticket-intel`
- **API only:** `uvicorn api.main:app --host 0.0.0.0 --port 8000`
