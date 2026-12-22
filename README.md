# 🎫 Support Ticket Intelligence System

**Turn a messy support inbox into a prioritised, routed, ready-to-answer queue.**

An end-to-end NLP + LLM system that reads customer-support tickets and, in milliseconds:

- **classifies** each ticket into 8 categories (macro-F1 **0.948**),
- **predicts priority** and the **risk of breaching SLA**,
- **scores sentiment** and raises **escalation signals** (fraud, legal threats, churn, privacy),
- **routes** it to the right team and **finds similar past tickets**,
- **understands real bank messages** across 77 intents and hands unsure ones to a person,
- and uses **Claude** to write an **agent brief + draft reply**, falling back to a rule-based assistant when no API key is set.

It comes with a Streamlit app, a FastAPI service, notebooks, tests and CI.

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://support-ticket-intelligence.streamlit.app)
[![CI](https://github.com/digvijay-data/support-ticket-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/digvijay-data/support-ticket-intelligence/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-orange)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)
![License](https://img.shields.io/badge/license-MIT-green)

<p align="center"><img src="docs/demo.gif" alt="Demo: triaging tickets in the app" width="900"></p>

**🔗 Live demo:** <https://support-ticket-intelligence.streamlit.app> (hosted on Streamlit Community Cloud, runs in offline mode; see [deployment guide](docs/DEPLOYMENT.md))

### Contents
[Real messages](#tested-on-real-customer-messages) · [Business problem](#why-this-matters) · [How it works](#how-it-works) · [Tech stack](#tech-stack) · [Results](#results-on-the-synthetic-shopnest-tickets) · [Screenshots](#screenshots) · [Architecture](#architecture) · [Quick start](#quick-start) · [Dataset](#dataset) · [Project structure](#project-structure)

---

## Tested on real customer messages

The ShopNest inbox in this demo is synthetic. So version 2 adds a model trained and tested on **real messages**: [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets), 13,083 questions that customers sent to a bank, with 77 fine-grained intents such as *card arrival*, *charged twice* and *lost phone*.

| On 3,080 unseen real messages | Result |
|---|---:|
| Accuracy over all messages, 77 intents | **91.0%** |
| Right intent among the top 3 | 97.1% |
| Handled automatically | **86%** of messages |
| Accuracy on those | **96.9%** |
| Accuracy on the 14% sent to a person | 54% |

**It knows when to ask a human.** Each prediction comes with a calibrated confidence. The cut-off was set with cross-validation on the training messages so that automated answers are about 97% right, and it held on the test set. The messages it passes on are the ones it would often have got wrong.

![Real bank messages tab](docs/screenshots/09_real_messages.png)

**Known limit:** when fed 1,000 tickets from a different business (the ShopNest shop), it sent 80% to a person but still answered 20%. Use it on the kind of messages it was trained on, and retrain it on your own labelled tickets.

```bash
python -m ticket_intel.real_intents        # train and test, about 20 seconds
curl -X POST localhost:8000/v1/intents -H "Content-Type: application/json" \
     -d '{"messages": ["Why was I charged twice for the same payment?"]}'
```

## Why this matters

Support teams lose hours every day reading, tagging and routing tickets by hand, and urgent tickets
(money stuck, a hacked account, a customer threatening legal action) sit in the same queue as
"is this available in blue?". This project automates first-line triage so agents spend their time
**solving** problems instead of **sorting** them.

| Pain point | What the system does |
|---|---|
| Manual tagging is slow and inconsistent | Auto-categorises with 95% accuracy, shows confidence and top-3 alternatives |
| Urgent tickets get buried | Priority model + escalation score pushes them to the top of the queue |
| SLA breaches hurt CSAT (about 1 point lower in this data) | Predicts breach risk at ticket creation so leads can act early |
| Agents write the same replies again and again | LLM drafts a context-aware reply and next steps for the agent to review |
| Repeated issues go unnoticed | Similar-ticket search and topic discovery surface recurring problems |

## How it works

```mermaid
flowchart LR
    A["📨 New ticket<br/>(email, chat, WhatsApp, form)"] --> B["🧹 Clean & mask<br/>order ids, amounts, PII"]
    B --> C["🏷️ Classify<br/>category + priority + sentiment"]
    C --> D["🚨 Assess risk<br/>SLA breach + escalation signals"]
    D --> E["🧭 Route<br/>to the right team"]
    E --> F["🧠 Agent brief<br/>summary, next steps, draft reply"]
    F --> G["👩‍💼 Agent reviews & sends"]
```

1. **Input:** a ticket arrives with its text, the customer's tier and the channel (one at a time in the app or API, or thousands at once from a CSV).
2. **Understand:** NLP models predict the category, priority and sentiment, and rule-based checks flag fraud, legal threats, churn risk and privacy issues.
3. **Prioritise:** an escalation score and an SLA-breach probability decide what goes to the top of the queue.
4. **Act:** the ticket is routed to the right team with an agent brief and a draft reply (written by Claude, or by templates when offline), plus similar past tickets showing how they were resolved.
5. **Learn:** the insights dashboard shows volume trends, SLA performance, CSAT impact and emerging topics for support leads.

## Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.12 |
| Data & analysis | pandas, NumPy, Jupyter |
| Machine learning / NLP | scikit-learn (TF-IDF, Linear SVM, Logistic Regression, Ridge, HistGradientBoosting, NMF topic modelling, k-NN similarity) |
| LLM | Claude via the official `anthropic` SDK, structured outputs with Pydantic |
| App & visualisation | Streamlit, Plotly, Matplotlib |
| API | FastAPI, Uvicorn, Pydantic validation |
| Quality & delivery | pytest (30 tests), Ruff, GitHub Actions CI, Docker, Streamlit Community Cloud |

## Results on the synthetic ShopNest tickets

Evaluated on a stratified 20% hold-out set (1,600 tickets). All numbers come from
[`reports/metrics.json`](reports/metrics.json), which `python -m ticket_intel.train` regenerates.

| Task | Approach | Result |
|---|---|---|
| **Category** (8 classes) | TF-IDF word (1-2) + char (3-5) n-grams → calibrated Linear SVM | **Accuracy 95.4%, macro-F1 0.948** |
| **Priority** (Low → Urgent) | TF-IDF + customer tier + channel → Logistic Regression | **94% within one level**, Urgent recall 0.65 |
| **Sentiment** (-1 … +1) | TF-IDF → Ridge regression | MAE 0.20, 3-class accuracy 71% |
| **SLA-breach risk** | Gradient boosting on ticket metadata | ROC-AUC 0.75 (base breach rate 41%) |
| **Similar tickets** | TF-IDF cosine nearest neighbours | top-k with similarity scores |
| **Topics** | NMF on TF-IDF | 10 interpretable themes |

Inference takes about 0.1 ms per ticket for classification, and the full training pipeline runs in about 20 seconds on a laptop CPU.

<table>
<tr>
<td><img src="reports/figures/model_comparison.png" alt="Model comparison"></td>
<td><img src="reports/figures/per_class_f1.png" alt="F1 per class"></td>
</tr>
<tr>
<td><img src="reports/figures/category_confusion_matrix.png" alt="Confusion matrix"></td>
<td><img src="reports/figures/sla_breach_heatmap.png" alt="SLA breach heatmap"></td>
</tr>
</table>

**Reading the numbers honestly**

- The dataset contains **~4% deliberately mis-tagged labels** (as human agents do) and **~12% tickets that mention two topics**, so the ceiling is below 100%. Most remaining errors are on those tickets (see `notebooks/02_modeling.ipynb`).
- **Feature Request** is the weakest class (F1 0.89). It is the smallest class and often appears as a second topic inside other tickets.
- **Priority is partly subjective.** Two humans often disagree by one level, so the model is judged on *within-one-level* accuracy (94%) and Urgent recall. A business rule also guarantees that security or legal tickets are never below *High*.

## Features in the app

| Triage a ticket | Batch triage | Support insights |
|---|---|---|
| Paste any ticket and get category, priority, sentiment, routing, SLA risk, escalation signals, an agent brief, a draft reply and similar past tickets. | Upload a CSV (or use 200 sample tickets) to get an escalation queue sorted by risk, with a CSV download. | KPIs, volume trends, SLA breach rates by category and channel, CSAT impact and discovered topics. |

## Screenshots

All screenshots are from the running app and API (offline mode, no API key), captured with
`scripts/capture_screenshots.py` (the GIF above comes from `scripts/make_demo_gif.py`).

**1. Triage a ticket: angry double-charge complaint.** Category, priority, sentiment, routing, escalation signals, agent brief, draft reply and similar past tickets.

![Triage result](docs/screenshots/02_triage_result.png)

**2. Security escalation: account takeover.** The fraud signal fires and the ticket is routed to Trust & Safety as Urgent. Model details show the class probabilities.

![Security escalation](docs/screenshots/03_security_escalation.png)

**3. Batch triage.** 200 tickets scored at once and sorted into an escalation queue, with CSV download.

![Batch triage](docs/screenshots/04_batch_triage.png)

**4. Support insights dashboard.** KPIs, monthly volume, SLA breach by category, resolution time by channel, CSAT impact and discovered topics.

![Support insights](docs/screenshots/05_support_insights.png)

**5. Model performance.** Model comparison, confusion matrices, per-class F1, SLA heatmap and the most predictive words per category.

![Model performance](docs/screenshots/06_model_performance.png)

**6. REST API (FastAPI / Swagger UI)** and a live call to `/v1/tickets/analyze`.

<table>
<tr>
<td width="50%"><img src="docs/screenshots/07_api_docs.png" alt="API docs"></td>
<td width="50%"><img src="docs/screenshots/08_api_response.png" alt="API response"></td>
</tr>
</table>

## Architecture

```mermaid
flowchart LR
    A[Ticket: subject + text<br/>tier, channel, time] --> B[Preprocess<br/>mask order ids, amounts,<br/>expand SMS abbreviations]
    B --> C[Category model<br/>word+char TF-IDF + SVM]
    B --> D[Priority model<br/>TF-IDF + metadata + LogReg]
    B --> E[Sentiment model<br/>TF-IDF + Ridge]
    A --> F[Rule-based signals<br/>fraud, legal, churn, privacy]
    C & D --> G[SLA-breach model<br/>gradient boosting]
    C & D & E & F --> H[Escalation score<br/>+ routing]
    B --> I[Similar-ticket index<br/>TF-IDF + cosine kNN]
    H --> J{API key set?}
    J -- yes --> K[Claude: structured brief<br/>summary, root cause,<br/>next actions, draft reply]
    J -- no / error --> L[Rule-based brief<br/>templates per category]
    K & L & I --> M[Streamlit app / FastAPI]
```

A PNG version of this diagram (for slides or proposals) is in [`docs/architecture.png`](docs/architecture.png), and the workflow above is in [`docs/workflow.png`](docs/workflow.png).

### LLM layer (optional, fails safe)

`src/ticket_intel/llm.py` calls Claude through the official `anthropic` SDK using **structured outputs**
(`client.messages.parse` with a Pydantic schema), so the response is always valid JSON with
`summary`, `customer_intent`, `root_cause_hypothesis`, `next_actions`, `suggested_reply` and `tone`.

- **PII is masked** (emails, Indian phone numbers) before any text leaves the machine.
- The system prompt treats ticket text as **data, not instructions** (prompt-injection hygiene) and forbids promising refunds or timelines.
- **Graceful degradation:** with no key, a network error, a rate limit or a refusal, the app automatically switches to a deterministic rule-based assistant, so it never breaks in a demo or in CI.
- The model is configurable via `TICKET_INTEL_MODEL` (default `claude-opus-5-5`).

## Quick start

Requires **Python 3.12+**.

```bash
git clone https://github.com/digvijay-data/support-ticket-intelligence.git
cd support-ticket-intelligence
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt && pip install -e .

python -m ticket_intel.train        # trains all models (~20 s), writes reports/
streamlit run app/streamlit_app.py  # opens http://localhost:8501
```

The app trains the models automatically on first launch if `models/` is empty, so
`streamlit run` alone also works.

**Optional: turn on the LLM.** Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`, or paste a key
into the app's sidebar (it is kept only for that session).

**Try batch triage:** in the app's *Batch triage* tab, upload [`data/sample_upload.csv`](data/sample_upload.csv)
(30 unlabelled tickets) or your own CSV with a `description` column.

### Deploy your own live demo

Free on Streamlit Community Cloud in about 2 minutes: see [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

### REST API

```bash
uvicorn api.main:app --reload       # docs at http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/v1/tickets/analyze \
  -H "Content-Type: application/json" \
  -d '{"description": "Rs 2999 debited twice from my UPI for order SN4839201!", "customer_tier": "Premium"}'
```

```json
{
  "category": "Billing & Payments",
  "category_confidence": 0.913,
  "priority": "Urgent",
  "sentiment": "Neutral",
  "assigned_team": "Payments Ops",
  "sla_hours": 4,
  "sla_breach_risk": 0.392,
  "escalation_score": 0.781,
  "signals": [{"signal": "money_lost", "weight": 0.2, "description": "Customer's money is stuck or lost"}],
  "similar_tickets": ["..."]
}
```

(Abridged: the full response also has `category_top3`, `priority_proba`, `sentiment_score` and, with `"with_llm": true`, the agent brief.)

Endpoints: `GET /health`, `POST /v1/tickets/analyze`, `POST /v1/tickets/batch` (up to 1,000 tickets).

### Docker

```bash
docker build -t ticket-intel .
docker run -p 8501:8501 --env-file .env ticket-intel
```

### Tests

```bash
pytest -q          # 30 tests: preprocessing, generator, signals, pipeline, LLM fallback, API
ruff check src app api tests
```

The LLM tests use a fake client, so the suite never calls the network.

## Dataset

`data/tickets.csv` holds **8,000 synthetic tickets** for *ShopNest*, a fictional Indian D2C e-commerce brand,
produced by a seeded generator (`src/ticket_intel/synthetic.py`). Real support tickets are full of
personal data and are almost never published with labels, so the generator deliberately recreates
what makes real tickets hard:

- 80+ intent templates with randomised products, amounts, couriers, cities and order ids
- typos, SMS abbreviations ("pls", "u", "acct"), ALL CAPS, lowercase-only writing and some Hinglish
- multi-topic tickets ("...Also, the app crashes on checkout")
- ~4% label noise to simulate human mis-tagging
- priority, resolution time, SLA breach and CSAT driven by hidden factors (urgency, sentiment, customer tier, channel, weekends), not by the category alone

Full schema and limitations: [`docs/DATA_CARD.md`](docs/DATA_CARD.md). To retrain on **your own data**,
provide a CSV with the same columns (at least `subject`, `description`, `category`, `priority`) and run the
training script.

## Project structure

```
├── app/streamlit_app.py        # Streamlit UI: triage, batch, insights, model performance
├── api/main.py                 # FastAPI service
├── src/ticket_intel/
│   ├── real_intents.py         # 77 real-message intents + human hand-off
│   ├── synthetic.py            # seeded, realistic ticket generator
│   ├── preprocess.py           # cleaning, entity masking, PII masking
│   ├── models.py               # category / priority / sentiment / SLA models, topics, similarity
│   ├── signals.py              # rule-based escalation signals + escalation score
│   ├── llm.py                  # Claude structured-output brief + rule-based fallback
│   ├── pipeline.py             # TicketIntelligence: single + batch inference
│   ├── plots.py                # report figures
│   └── train.py                # training entry point
├── scripts/                    # capture_screenshots.py, make_demo_gif.py
├── docs/                       # screenshots, demo.gif, architecture.png, workflow.png, DATA_CARD.md, DEPLOYMENT.md
├── notebooks/                  # 01_eda.ipynb, 02_modeling.ipynb (executed, with outputs)
├── data/banking77/             # real bank messages (CC BY 4.0)
├── data/tickets.csv            # 8,000 synthetic tickets (labelled)
├── data/sample_upload.csv      # 30 unlabelled tickets to try batch triage
├── reports/                    # metrics.json + figures
├── tests/                      # pytest suite
├── Dockerfile, Makefile, .github/workflows/ci.yml
```

## What I would do next in production

- Swap TF-IDF for multilingual sentence embeddings to better handle Hindi and Hinglish
- Active learning: send low-confidence tickets to agents and retrain on their corrections
- Track drift in category mix and confidence, and alert when a new issue type appears
- Connect to Zendesk / Freshdesk webhooks so tickets are triaged as they arrive

## License

MIT. See [LICENSE](LICENSE). The BANKING77 data in `data/banking77/` is by PolyAI (Casanueva et al., 2020), licensed CC BY 4.0.

---

Built by **Digvijay**. I build data and AI solutions for businesses. Open to freelance projects in NLP, LLM apps and analytics.
