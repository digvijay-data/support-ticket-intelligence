"""Streamlit demo: Support Ticket Intelligence System.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ticket_intel import real_intents
from ticket_intel.llm import LLMAssistant
from ticket_intel.pipeline import DEFAULT_ARTIFACTS, TicketIntelligence
from ticket_intel.synthetic import CHANNELS, TIERS

st.set_page_config(page_title="Support Ticket Intelligence", page_icon="🎫", layout="wide")

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PRIORITY_COLORS = {"Urgent": "#dc3c3d", "High": "#f18a59", "Medium": "#fbb315", "Low": "#0aac23"}
PRIORITY_ICON = {"Urgent": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}
SENTIMENT_ICON = {"Negative": "😠", "Neutral": "😐", "Positive": "🙂"}

EXAMPLES = {
    "💳 Double charge (angry)": ("Charged twice", ("I was charged twice for order SN4839201. Rs 2999 got debited two "
                                 "times from my UPI. This is the third time I am contacting you. Worst service ever.")),
    "🔐 Account takeover": ("Security concern", ("Someone else logged into my account and placed an order. My saved "
                           "addresses and phone number were changed. Please secure it immediately!")),
    "📦 Late delivery": ("Where is my order", ("My order SN5512093 was supposed to be delivered 5 days ago but it has "
                        "not arrived. Delhivery has not updated tracking. Pls help")),
    "🐞 Bug report": ("Found a bug", ("Applying a coupon on the Android app removes items from the cart. Happens every "
                     "time, reproducible.")),
    "💡 Feature idea": ("Suggestion", ("It would be great if you could add dark mode in the app. Love your app "
                       "otherwise. No rush.")),
    "↩️ Refund pending (Hinglish)": ("Refund", ("Returned the running shoes 10 days ago, refund of Rs 1499 abhi tak nahi "
                                     "aaya. Kab tak hoga?")),
}


@st.cache_resource(show_spinner="Training models on first run (about 30 seconds)...")
def load_engine() -> TicketIntelligence:
    if not DEFAULT_ARTIFACTS.exists():
        from ticket_intel.train import main as train_main
        train_main(["--no-figures"])
    return TicketIntelligence.load(DEFAULT_ARTIFACTS, llm=LLMAssistant())


@st.cache_resource(show_spinner="Training the real-message model on first run (about 20 seconds)...")
def load_intents() -> real_intents.IntentModel:
    return real_intents.load_or_train()


@st.cache_data
def load_tickets() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "tickets.csv", parse_dates=["created_at"], keep_default_na=False)


def load_metrics() -> dict | None:
    p = ROOT / "reports" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


st.markdown("""<style>
.cards{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin-bottom:14px}
.card{border:1px solid #e3e8ef;border-radius:10px;padding:10px 14px;background:#f8fafd}
.card .lbl{font-size:.78rem;color:#666;text-transform:uppercase;letter-spacing:.04em}
.card .val{font-size:1.15rem;font-weight:650;color:#191919;margin-top:2px}
.card .sub{font-size:.8rem;color:#666}
</style>""", unsafe_allow_html=True)

# Streamlit Community Cloud: secrets -> environment, so the LLM layer picks them up
try:
    for _k in ("ANTHROPIC_API_KEY", "TICKET_INTEL_MODEL"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:  # no secrets file locally; secrets are optional
    pass

engine = load_engine()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🎫 Ticket Intelligence")
    st.caption("NLP triage + LLM agent assist for customer support teams.")
    st.subheader("LLM settings")
    key = st.text_input("Anthropic API key (optional)", type="password",
                        help="Without a key the app uses a rule-based assistant. The key stays in this session only.")
    model = st.text_input("Model", os.getenv("TICKET_INTEL_MODEL", "claude-opus-5-5"))
    if key:
        engine.llm = LLMAssistant(model=model, api_key=key)
    if engine.llm.available:
        st.success(f"LLM enabled: {engine.llm.model}")
    else:
        st.info("Offline mode: rule-based summaries and reply templates.")
    st.divider()
    st.caption(f"Category model: {engine.a.get('category_model_name', 'n/a')}")
    st.caption("Data: synthetic ShopNest tickets and real BANKING77 messages (see README).")

tab_triage, tab_real, tab_batch, tab_insights, tab_perf = st.tabs(
    ["🔎 Triage a ticket", "🏦 Real bank messages", "📥 Batch triage", "📊 Support insights", "🧪 Model performance"])

# ------------------------------------------------------------------ triage
with tab_triage:
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        ex = st.selectbox("Load an example", ["(write your own)", *EXAMPLES])
        subj0, desc0 = EXAMPLES.get(ex, ("", ""))
        subject = st.text_input("Subject", subj0)
        description = st.text_area("Ticket text", desc0, height=170,
                                   placeholder="Paste a customer email, chat message or form submission...")
        c1, c2 = st.columns(2)
        tier = c1.selectbox("Customer tier", TIERS, index=2)
        channel = c2.selectbox("Channel", CHANNELS, index=0)
        use_llm = st.toggle("Generate agent brief and draft reply", value=True)
        run = st.button("Analyze ticket", type="primary", use_container_width=True)

    with right:
        if run and description.strip():
            with st.spinner("Analyzing..."):
                r = engine.analyze(description, subject=subject, customer_tier=tier, channel=channel,
                                   with_llm=use_llm, n_similar=3)
            cards = [
                ("Category", r.category, f"{r.category_confidence:.0%} confidence"),
                ("Priority", f"{PRIORITY_ICON[r.priority]} {r.priority}", f"SLA target {r.sla_hours} h"),
                ("Sentiment", f"{SENTIMENT_ICON[r.sentiment]} {r.sentiment}", f"score {r.sentiment_score:+.2f}"),
                ("Route to", r.assigned_team, "suggested team"),
            ]
            st.markdown('<div class="cards">' + "".join(
                f'<div class="card"><div class="lbl">{a}</div><div class="val">{b}</div><div class="sub">{c}</div></div>'
                for a, b, c in cards) + "</div>", unsafe_allow_html=True)

            g1, g2 = st.columns(2)
            g1.progress(r.escalation_score, text=f"Escalation score: {r.escalation_score:.0%}")
            g2.progress(r.sla_breach_risk, text=f"SLA breach risk: {r.sla_breach_risk:.0%}")
            if r.signals:
                st.warning("**Escalation signals:** " + " · ".join(s["description"] for s in r.signals))

            with st.expander("Model details"):
                d1, d2 = st.columns(2)
                d1.write("**Top-3 categories**")
                d1.dataframe(pd.DataFrame(r.category_top3, columns=["category", "probability"]),
                             hide_index=True, use_container_width=True)
                d2.write("**Priority probabilities**")
                d2.dataframe(pd.DataFrame(r.priority_proba.items(), columns=["priority", "probability"])
                             .sort_values("probability", ascending=False), hide_index=True, use_container_width=True)

            if r.insight:
                src = "Claude" if r.insight_source == "llm" else "rule-based fallback"
                st.subheader(f"🧠 Agent brief ({src})")
                ins = r.insight
                st.markdown(f"**Summary:** {ins['summary']}")
                st.markdown(f"**Customer intent:** {ins['customer_intent']}  ·  **Tone:** {ins['tone']}")
                st.markdown(f"**Root cause hypothesis:** {ins['root_cause_hypothesis']}")
                st.markdown("**Next actions:**\n" + "\n".join(f"1. {a}" for a in ins["next_actions"]))
                st.text_area("Draft reply (edit before sending)", ins["suggested_reply"], height=170)
                if r.insight_source == "rules" and engine.llm.last_error:
                    st.caption(f"LLM call failed, fallback used: {engine.llm.last_error[:160]}")

            if r.similar_tickets:
                st.subheader("🔁 Similar past tickets")
                sim = pd.DataFrame(r.similar_tickets)[["similarity", "ticket_id", "category", "priority",
                                                      "resolution_hours", "description"]]
                st.dataframe(sim, hide_index=True, use_container_width=True)
        elif run:
            st.error("Please enter the ticket text.")
        else:
            st.info("Pick an example or paste a ticket, then press **Analyze ticket**.")

# ------------------------------------------------------------------ real customer messages
REAL_EXAMPLES = ["I still have not received my new card, I ordered over a week ago.",
                 "Why was I charged twice for the same payment?",
                 "My phone was stolen, what should I do about the app?",
                 "Is there a fee if I top up with a foreign card?",
                 "It is not working and I am upset",
                 "Do you sell running shoes in size 9?"]
with tab_real:
    st.write("This model is trained and tested on **real messages** from bank customers (BANKING77, 77 intents). "
             "It answers when it is confident and hands the rest to a person.")
    pick = st.selectbox("Load a message", ["(write your own)", *REAL_EXAMPLES], index=1)
    message = st.text_area("Customer message", "" if pick.startswith("(") else pick, height=80)
    intents = load_intents()
    if message.strip():
        p = intents.predict([message])[0]
        c1, c2, c3 = st.columns([2, 1, 2])
        c1.metric("Intent", real_intents.readable(p.intent))
        c2.metric("Confidence", f"{p.confidence:.0%}")
        c3.metric("Decision", "👤 Send to a person" if p.needs_human else "🤖 Handle automatically")
        st.caption("Next best: " + ", ".join(real_intents.readable(a) for a in p.alternatives)
                   + f". Messages under {intents.threshold:.0%} confidence go to a person.")
    if real_intents.REPORT_PATH.exists():
        bm = json.loads(real_intents.REPORT_PATH.read_text())
        st.subheader("Results on 3,080 unseen real messages")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Accuracy, all messages", f"{bm['accuracy']:.1%}")
        k2.metric("Right intent in top 3", f"{bm['top3_accuracy']:.1%}")
        k3.metric("Handled automatically", f"{bm['automated_share']:.0%}")
        k4.metric("Accuracy when automated", f"{bm['automated_accuracy']:.1%}")
        curve = pd.DataFrame(bm["curve"])
        fig = px.line(curve, x="automated_share", y="accuracy", markers=True, hover_data=["min_confidence"],
                      title="Trade-off: automate more, or be right more often",
                      labels={"automated_share": "Share of messages handled automatically", "accuracy": "Accuracy",
                              "min_confidence": "Minimum confidence"}, color_discrete_sequence=SERIES[:1])
        fig.add_scatter(x=[bm["automated_share"]], y=[bm["automated_accuracy"]], mode="markers+text",
                        text=["current setting"], textposition="bottom left", showlegend=False,
                        marker=dict(size=13, color=SERIES[1]))
        fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ batch
with tab_batch:
    st.write("Upload a CSV with a `description` column (optional: `subject`, `customer_tier`, `channel`, "
             "`created_at`). Or try it on 200 sample tickets.")
    st.download_button("Download a sample CSV to try", (ROOT / "data" / "sample_upload.csv").read_bytes(),
                       "sample_upload.csv", "text/csv")
    up = st.file_uploader("CSV file", type="csv")
    use_sample = st.button("Use 200 sample tickets")
    batch = None
    if up is not None:
        batch = pd.read_csv(up)
    elif use_sample:
        batch = load_tickets().sample(200, random_state=7)[
            ["ticket_id", "created_at", "channel", "customer_tier", "subject", "description"]]
    if batch is not None:
        if "description" not in batch:
            st.error("The CSV needs a `description` column.")
        else:
            out = engine.analyze_batch(batch.head(5000))
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Tickets", f"{len(out):,}")
            k2.metric("Urgent + High", f"{out['pred_priority'].isin(['Urgent', 'High']).mean():.0%}")
            k3.metric("Negative sentiment", f"{(out['pred_sentiment'] == 'Negative').mean():.0%}")
            k4.metric("High SLA risk (>50%)", f"{(out['sla_breach_risk'] > 0.5).mean():.0%}")
            c1, c2 = st.columns(2)
            vc = out["pred_category"].value_counts().reset_index()
            c1.plotly_chart(px.bar(vc, x="count", y="pred_category", orientation="h", title="Predicted category",
                                   color_discrete_sequence=SERIES[:1]).update_layout(yaxis_title=None,
                                                                                      yaxis={"categoryorder": "total ascending"}),
                            use_container_width=True)
            pc = out["pred_priority"].value_counts().reindex(["Urgent", "High", "Medium", "Low"]).fillna(0).reset_index()
            c2.plotly_chart(px.bar(pc, x="pred_priority", y="count", title="Predicted priority",
                                   color="pred_priority", color_discrete_map=PRIORITY_COLORS)
                            .update_layout(showlegend=False, xaxis_title=None), use_container_width=True)
            st.subheader("Escalation queue (highest score first)")
            cols = [c for c in ["ticket_id", "subject", "description", "pred_category", "pred_priority",
                                "pred_sentiment", "routed_team", "escalation_score", "sla_breach_risk", "signals"]
                    if c in out]
            st.dataframe(out.sort_values("escalation_score", ascending=False)[cols], hide_index=True,
                         use_container_width=True)
            st.download_button("Download results (CSV)", out.to_csv(index=False), "triaged_tickets.csv",
                               "text/csv")

# ------------------------------------------------------------------ insights
with tab_insights:
    df = load_tickets()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tickets (12 months)", f"{len(df):,}")
    k2.metric("Median resolution", f"{df['resolution_hours'].median():.1f} h")
    k3.metric("SLA breach rate", f"{df['sla_breached'].mean():.0%}")
    k4.metric("Average CSAT", f"{df['csat'].mean():.2f} / 5")

    c1, c2 = st.columns(2)
    monthly = (df.assign(month=df["created_at"].dt.to_period("M").dt.to_timestamp())
               .groupby(["month", "priority"]).size().reset_index(name="tickets"))
    c1.plotly_chart(px.line(monthly, x="month", y="tickets", color="priority", title="Monthly volume by priority",
                            color_discrete_map=PRIORITY_COLORS,
                            category_orders={"priority": ["Urgent", "High", "Medium", "Low"]}),
                    use_container_width=True)
    by_cat = df.groupby("category").agg(breach_rate=("sla_breached", "mean"), csat=("csat", "mean"),
                                        tickets=("ticket_id", "count")).reset_index()
    c2.plotly_chart(px.bar(by_cat.sort_values("breach_rate"), x="breach_rate", y="category", orientation="h",
                           title="SLA breach rate by category", color_discrete_sequence=SERIES[:1])
                    .update_layout(xaxis_tickformat=".0%", yaxis_title=None), use_container_width=True)

    c3, c4 = st.columns(2)
    ch = df.groupby("channel").agg(median_hours=("resolution_hours", "median")).reset_index()
    c3.plotly_chart(px.bar(ch.sort_values("median_hours"), x="median_hours", y="channel", orientation="h",
                           title="Median resolution time by channel (hours)", color_discrete_sequence=SERIES[:1])
                    .update_layout(yaxis_title=None), use_container_width=True)
    cs = df.groupby("sla_breached")["csat"].mean().rename({True: "SLA breached", False: "Within SLA"}).reset_index()
    c4.plotly_chart(px.bar(cs, x="sla_breached", y="csat", title="Average CSAT: within SLA vs breached",
                           color_discrete_sequence=SERIES[:1]).update_layout(xaxis_title=None, yaxis_range=[1, 5]),
                    use_container_width=True)

    st.subheader("Discovered topics (NMF)")
    topics = engine.a.get("topics", [])
    st.dataframe(pd.DataFrame([{"topic": t["topic"], "share": f"{t['share']:.0%}",
                                "top terms": ", ".join(t["terms"])} for t in topics]),
                 hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ performance
with tab_perf:
    m = load_metrics()
    if not m:
        st.info("Run `python -m ticket_intel.train` to produce metrics and figures.")
    else:
        best = m["category"]["best_model"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Category macro-F1", f"{m['category']['models'][best]['macro_f1']:.3f}")
        k2.metric("Priority within one level", f"{m['priority']['within_one_level']:.0%}")
        k3.metric("Sentiment MAE", f"{m['sentiment']['mae']:.3f}")
        k4.metric("SLA-breach ROC-AUC", f"{m['sla_breach']['roc_auc']:.3f}")
        st.dataframe(pd.DataFrame(m["category"]["models"]).T, use_container_width=True)
        figs = ROOT / "reports" / "figures"
        c1, c2 = st.columns(2)
        for i, name in enumerate(["category_confusion_matrix", "per_class_f1", "priority_confusion_matrix",
                                  "sla_breach_heatmap"]):
            p = figs / f"{name}.png"
            if p.exists():
                (c1 if i % 2 == 0 else c2).image(str(p))
        st.subheader("Most predictive words per category")
        st.dataframe(pd.DataFrame({k: ", ".join(v) for k, v in m["top_terms"].items()}.items(),
                                  columns=["category", "top words"]), hide_index=True, use_container_width=True)
