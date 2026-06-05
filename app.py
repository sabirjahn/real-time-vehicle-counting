"""
Beautiful Streamlit dashboard for live YouTube traffic counting.

- Launches/stops the detection worker (worker.py) as a subprocess.
- Shows the live annotated frame + real-time per-class counts.
- Hourly and daily statistics with Plotly charts.
- "Ask the dashboard" GPT chat grounded in the current stats.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import json
import os
import subprocess
import sys
from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st

import config
import db

st.set_page_config(page_title="Traffic Vision", page_icon="🚦", layout="wide")
db.init_db()

# ------------------------------- styling -------------------------------
st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(180deg,#0b1220 0%,#0e1628 100%); }
      h1,h2,h3,h4 { color:#e6edf7 !important; }
      .metric-card {
        background:linear-gradient(145deg,#16213e,#1b2746);
        border:1px solid #25325a; border-radius:18px; padding:18px 20px;
        box-shadow:0 8px 24px rgba(0,0,0,.35);
      }
      .metric-card .label { color:#9fb0d0; font-size:.8rem; text-transform:uppercase;
        letter-spacing:.08em; }
      .metric-card .value { color:#fff; font-size:2.2rem; font-weight:700; line-height:1; }
      .pill { display:inline-block; padding:2px 10px; border-radius:999px;
        font-size:.72rem; font-weight:600; }
      [data-testid="stSidebar"] { background:#0a101f; }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_TEMPLATE = "plotly_dark"


# ----------------------------- worker control -----------------------------
def worker_running():
    proc = st.session_state.get("worker_proc")
    return proc is not None and proc.poll() is None


def start_worker(url):
    if worker_running():
        return
    proc = subprocess.Popen(
        [sys.executable, os.path.join(config.HERE, "worker.py"), "--url", url],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    st.session_state.worker_proc = proc


def stop_worker():
    proc = st.session_state.get("worker_proc")
    if proc is not None and proc.poll() is None:
        proc.terminate()
    st.session_state.worker_proc = None


def read_status():
    if os.path.exists(config.STATUS_PATH):
        try:
            with open(config.STATUS_PATH) as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


# -------------------------------- sidebar --------------------------------
with st.sidebar:
    st.title("🚦 Traffic Vision")
    st.caption("Live YouTube vehicle counting")

    url = st.text_input("YouTube live URL",
                        placeholder="https://www.youtube.com/watch?v=...")
    c1, c2 = st.columns(2)
    if c1.button("▶ Start", use_container_width=True, type="primary"):
        if url.strip():
            start_worker(url.strip())
            st.success("Worker started")
        else:
            st.warning("Paste a YouTube URL first")
    if c2.button("⏹ Stop", use_container_width=True):
        stop_worker()
        st.info("Worker stopped")

    status = read_status()
    state = status.get("state", "idle")
    color = {"running": "#10b981", "starting": "#f59e0b",
             "error": "#ef4444"}.get(state, "#64748b")
    st.markdown(
        f"<span class='pill' style='background:{color}22;color:{color};'>● {state}</span>"
        f"&nbsp; <small style='color:#9fb0d0'>{status.get('fps','–')} fps</small>",
        unsafe_allow_html=True,
    )
    if status.get("state") == "error":
        st.error(status.get("error", "unknown error"))

    st.divider()
    refresh = st.toggle("Auto-refresh (3s)", value=True)
    st.caption(f"Model: `{os.path.basename(config.MODEL_PATH)}`")
    if st.button("🗑 Reset database"):
        db.reset_db()
        st.success("Cleared")

# Only the live section (below) re-runs on this interval — not the whole page,
# so the chat and your scroll position stay put.
auto_interval = 3 if refresh else None


# -------------------------------- header --------------------------------
st.markdown("## Live Traffic Dashboard")


@st.fragment(run_every=auto_interval)
def live_section():
    """Auto-refreshing block. Only this re-runs every few seconds."""
    today = date.today().isoformat()
    totals_today = db.totals_by_class(today)
    totals_all = db.totals_by_class()

    cols = st.columns(4)
    for col, cls in zip(cols, config.TARGET_CLASSES):
        clr = config.CLASS_COLORS.get(cls, "#3b82f6")
        col.markdown(
            f"""<div class='metric-card'>
                  <div class='label'>{cls}</div>
                  <div class='value' style='color:{clr}'>{totals_today.get(cls,0)}</div>
                  <div style='color:#6b7a99;font-size:.75rem'>all-time {totals_all.get(cls,0)}</div>
                </div>""",
            unsafe_allow_html=True,
        )

    st.write("")
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown("#### 📹 Live feed")
        if os.path.exists(config.FRAME_PATH):
            st.image(config.FRAME_PATH, use_container_width=True)
        else:
            st.info("Start the worker to see the annotated live feed.")

    with right:
        st.markdown("#### ⏱ Recent crossings")
        rows = db.recent_events(12)
        if rows:
            df = pd.DataFrame(rows, columns=["time", "class", "direction"])
            df["time"] = pd.to_datetime(df["time"]).dt.strftime("%H:%M:%S")
            st.dataframe(df, hide_index=True, use_container_width=True, height=320)
        else:
            st.caption("No crossings counted yet.")

    # ---- charts ----
    st.markdown("### 📊 Statistics")
    tab_hour, tab_day = st.tabs(["By hour (today)", "By day"])

    with tab_hour:
        hourly = db.hourly_breakdown(today)
        if hourly:
            dfh = pd.DataFrame(hourly, columns=["hour", "class", "count"])
            fig = px.bar(dfh, x="hour", y="count", color="class",
                         color_discrete_map=config.CLASS_COLORS,
                         template=PLOTLY_TEMPLATE, barmode="stack")
            fig.update_layout(xaxis=dict(title="Hour of day", dtick=1, range=[-0.5, 23.5]),
                              yaxis_title="Vehicles", legend_title="", height=380,
                              margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("No data for today yet.")

    with tab_day:
        daily = db.daily_breakdown(14)
        if daily:
            dfd = pd.DataFrame(daily, columns=["day", "class", "count"])
            fig = px.bar(dfd, x="day", y="count", color="class",
                         color_discrete_map=config.CLASS_COLORS,
                         template=PLOTLY_TEMPLATE, barmode="group")
            fig.update_layout(xaxis_title="Day", yaxis_title="Vehicles", legend_title="",
                              height=380, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("No daily data yet.")


live_section()


# ------------------------------ GPT chat ------------------------------
st.markdown("### 🤖 Ask the dashboard")


def build_context():
    """Compact, factual snapshot of the stats for the model to reason over."""
    today = date.today().isoformat()
    hourly = db.hourly_breakdown(today)
    daily = db.daily_breakdown(14)
    return {
        "today": today,
        "totals_today": db.totals_by_class(today),
        "totals_all_time": db.totals_by_class(),
        "hourly_today": [{"hour": h, "class": c, "count": n} for h, c, n in hourly],
        "daily_last_14d": [{"day": d, "class": c, "count": n} for d, c, n in daily],
    }


def ask_gpt(question, api_key, model="gpt-4o-mini"):
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    context = json.dumps(build_context(), indent=2)
    system = (
        "You are a traffic-analytics assistant embedded in a live vehicle-counting "
        "dashboard. Answer ONLY from the JSON statistics provided. The vehicle "
        "classes are bus, car, motorcycle, shuttle. Be concise, cite concrete "
        "numbers, and if the data doesn't contain the answer, say so."
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"DASHBOARD DATA:\n{context}\n\nQUESTION: {question}"},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content


api_key = os.getenv("OPENAI_API_KEY", "")
with st.expander("⚙️ OpenAI settings", expanded=not api_key):
    api_key = st.text_input("OpenAI API key", value=api_key, type="password")
    gpt_model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)

if "chat" not in st.session_state:
    st.session_state.chat = []

for role, msg in st.session_state.chat:
    with st.chat_message(role):
        st.markdown(msg)

prompt = st.chat_input("e.g. Which hour had the most buses today?")
if prompt:
    st.session_state.chat.append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        if not api_key:
            answer = "⚠️ Add your OpenAI API key in the settings above to enable chat."
        else:
            try:
                answer = ask_gpt(prompt, api_key, gpt_model)
            except Exception as e:
                answer = f"❌ Error calling OpenAI: {e}"
        st.markdown(answer)
    st.session_state.chat.append(("assistant", answer))
