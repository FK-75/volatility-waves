from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import yfinance as yf

from src.models.dataset import VolDataset
from src.models.inference import infer_latest, load_bundle
from src.simulation.paths import (
    ai_vol_paths,
    forecast_sigma_curve,
    gbm_paths,
    percentile_bands,
    regime_parameters,
    regime_paths,
    risk_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REGIME_LABELS = {0: "Low", 1: "Normal", 2: "High stress"}

st.set_page_config(layout="wide", page_title="Vol Waves", page_icon="〰️")

# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@400;600;700;800&display=swap');

/* ── Base ── */
html, body, [data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main {
    background: #070b12 !important;
    color: #c8d6e8 !important;
}

/* ── Hide the sidebar collapse arrow button ── */
[data-testid="stSidebarCollapseButton"],
button[kind="header"],
[data-testid="collapsedControl"] {
    display: none !important;
}

/* ── Sidebar shell ── */
[data-testid="stSidebar"] {
    background: #0b1220 !important;
    border-right: 1px solid #172233 !important;
}

/* Reset the wildcard colour override that was bleeding into icons ── */
[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem !important;
}

/* Sidebar text — targeted, not wildcard */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span:not([data-testid]),
[data-testid="stSidebar"] .stMarkdown {
    color: #7a9bbf !important;
    font-family: 'DM Mono', monospace !important;
}
[data-testid="stSidebar"] label {
    color: #3d5a78 !important;
    font-size: 10px !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    font-family: 'DM Mono', monospace !important;
}
[data-testid="stSidebar"] .stRadio label {
    color: #7a9bbf !important;
    font-size: 13px !important;
    text-transform: none;
    letter-spacing: 0;
}

/* ── Sidebar brand block ── */
.sidebar-brand {
    font-family: 'Syne', sans-serif !important;
    font-weight: 800;
    font-size: 20px;
    color: #e8f4ff !important;
    letter-spacing: -0.03em;
    line-height: 1.1;
    padding: 4px 0 18px;
    border-bottom: 1px solid #172233;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.sidebar-brand .brand-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: #38bdf8;
    box-shadow: 0 0 8px #38bdf8;
    flex-shrink: 0;
}
.sidebar-brand .brand-sub {
    font-family: 'DM Mono', monospace !important;
    font-size: 9px;
    font-weight: 400;
    color: #2a4560 !important;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    display: block;
    margin-top: 2px;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: #0c1624 !important;
    border: 1px solid #172840 !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    transition: border-color 0.2s;
}
[data-testid="stMetric"]:hover {
    border-color: #243d5a !important;
}
[data-testid="stMetricLabel"] > div {
    color: #3d5a78 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 10px !important;
    text-transform: uppercase;
    letter-spacing: 0.12em;
}
[data-testid="stMetricValue"] > div {
    color: #a8d8f0 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 20px !important;
    font-weight: 500 !important;
}
[data-testid="stMetricDelta"] > div {
    font-family: 'DM Mono', monospace !important;
    font-size: 11px !important;
}

/* ── Charts ── */
[data-testid="stPlotlyChart"] {
    border: 1px solid #172233 !important;
    border-radius: 14px !important;
    overflow: hidden;
    background: #070b12 !important;
}

/* ── Expander ── */
[data-testid="stExpander"] {
    background: #0c1624 !important;
    border: 1px solid #172233 !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary {
    color: #3d5a78 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 11px !important;
}

/* ── Alerts ── */
[data-testid="stAlert"] {
    background: #0c1624 !important;
    border: 1px solid #172840 !important;
    border-radius: 10px !important;
    color: #7a9bbf !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
}

/* ── Typography ── */
h1, h2, h3 { font-family: 'Syne', sans-serif !important; color: #ddeeff !important; }
h2 { font-weight: 700 !important; font-size: 17px !important; letter-spacing: -0.01em; }
h3 { font-weight: 600 !important; font-size: 14px !important; }

/* ── Divider ── */
.vol-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #172840 40%, #172840 60%, transparent);
    margin: 18px 0;
}

/* ── Regime badges ── */
.regime-low    { color: #34d399; background: rgba(52,211,153,0.1);  border: 1px solid rgba(52,211,153,0.2);  padding: 3px 11px; border-radius: 20px; font-size: 11px; font-family: 'DM Mono', monospace; white-space: nowrap; }
.regime-normal { color: #60c8f0; background: rgba(96,200,240,0.1);  border: 1px solid rgba(96,200,240,0.2);  padding: 3px 11px; border-radius: 20px; font-size: 11px; font-family: 'DM Mono', monospace; white-space: nowrap; }
.regime-stress { color: #f87171; background: rgba(248,113,113,0.1); border: 1px solid rgba(248,113,113,0.2); padding: 3px 11px; border-radius: 20px; font-size: 11px; font-family: 'DM Mono', monospace; white-space: nowrap; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #070b12; }
::-webkit-scrollbar-thumb { background: #172840; border-radius: 2px; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Three.js animated header
# ---------------------------------------------------------------------------
def threejs_header(regime_prob_stress: float, predicted_vol: float) -> None:
    speed      = 0.3 + float(regime_prob_stress) * 2.2
    turbulence = 0.4 + float(predicted_vol) * 3.0
    stress     = float(regime_prob_stress)
    stress_pct = f"{stress:.0%}"
    if stress > 0.4:
        stress_col = "#f87171"
    elif stress < 0.2:
        stress_col = "#34d399"
    else:
        stress_col = "#7dd3f5"

    html = f"""
<div id="vw-wrap" style="width:100%;height:200px;border-radius:14px;overflow:hidden;
     border:1px solid #1e3050;background:#060a12;margin-bottom:24px;position:relative;">
  <canvas id="vw-c" style="position:absolute;top:0;left:0;width:100%;height:100%;"></canvas>
  <div style="position:absolute;top:0;left:0;right:0;bottom:0;display:flex;
       align-items:center;padding:0 40px;pointer-events:none;">
    <div>
      <div style="font-family:'Syne',sans-serif;font-weight:800;font-size:36px;
           color:#e8f2ff;letter-spacing:-0.04em;line-height:1;margin-bottom:6px;">
        Vol Waves
      </div>
      <div style="font-family:'DM Mono',monospace;font-size:11px;color:#2a4a6a;
           letter-spacing:0.14em;text-transform:uppercase;">
        Transformer &middot; Monte Carlo &middot; Risk
      </div>
    </div>
    <div style="margin-left:auto;text-align:right;">
      <div style="font-family:'DM Mono',monospace;font-size:10px;color:#2a4a6a;
           letter-spacing:0.12em;text-transform:uppercase;margin-bottom:4px;">Stress signal</div>
      <div style="font-family:'DM Mono',monospace;font-size:32px;font-weight:500;
           color:{stress_col};line-height:1;">{stress_pct}</div>
    </div>
  </div>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
(function() {{
  if (!window.THREE) return;
  const wrap = document.getElementById('vw-wrap');
  const canvas = document.getElementById('vw-c');
  const W = wrap.offsetWidth || 900, H = 200;
  const renderer = new THREE.WebGLRenderer({{ canvas, alpha: true, antialias: true }});
  renderer.setSize(W, H);
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene  = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-W/2, W/2, H/2, -H/2, 0.1, 10);
  camera.position.z = 5;
  const N = 200, spd = {speed:.3f}, turb = {turbulence:.3f};
  const stress = {stress:.4f};
  const col = new THREE.Color(
    stress > 0.5 ? 0.97 : 0.12 + stress * 0.4,
    Math.max(0, stress < 0.3 ? 0.83 - stress * 0.5 : 0.68 - stress),
    stress < 0.4 ? 0.96 : Math.max(0, 0.96 - stress * 1.2)
  );
  const pos = new Float32Array(N * 3);
  const vel = [];
  for (let i = 0; i < N; i++) {{
    pos[i*3] = (Math.random()-0.5)*W;
    pos[i*3+1] = (Math.random()-0.5)*H;
    pos[i*3+2] = 0;
    const a = Math.random()*Math.PI*2, s = (0.3+Math.random()*0.7)*spd;
    vel.push(Math.cos(a)*s, Math.sin(a)*s);
  }}
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const mat = new THREE.PointsMaterial({{ color: col, size: 2.0, transparent: true, opacity: 0.5, sizeAttenuation: false }});
  scene.add(new THREE.Points(geo, mat));
  let t = 0;
  (function animate() {{
    requestAnimationFrame(animate);
    t += 0.016;
    for (let i = 0; i < N; i++) {{
      const n = Math.sin(t*0.7+i*0.3)*turb;
      pos[i*3]   += vel[i*2]   + n*0.2;
      pos[i*3+1] += vel[i*2+1] + Math.cos(t*0.5+i*0.2)*turb*0.2;
      if (pos[i*3]   >  W/2) pos[i*3]   = -W/2;
      if (pos[i*3]   < -W/2) pos[i*3]   =  W/2;
      if (pos[i*3+1] >  H/2) pos[i*3+1] = -H/2;
      if (pos[i*3+1] < -H/2) pos[i*3+1] =  H/2;
    }}
    geo.attributes.position.needsUpdate = true;
    renderer.render(scene, camera);
  }})();
}})();
</script>
"""
    components.html(html, height=214)


# ---------------------------------------------------------------------------
# Dark Plotly fan chart
# ---------------------------------------------------------------------------
def make_fan_chart(
    history: pd.Series,
    future_index: pd.DatetimeIndex,
    bands: dict[int, np.ndarray],
    compact: bool = False,
) -> go.Figure:
    height = 280 if compact else 420
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history.index, y=history.values, mode="lines",
        name="History", line={"color": "#a8c4d8", "width": 2}))
    fig.add_trace(go.Scatter(x=future_index, y=bands[95], mode="lines",
        line={"color": "rgba(0,0,0,0)"}, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=future_index, y=bands[5], mode="lines",
        line={"color": "rgba(0,0,0,0)"}, fill="tonexty",
        fillcolor="rgba(125,211,245,0.07)", name="5–95%"))
    fig.add_trace(go.Scatter(x=future_index, y=bands[75], mode="lines",
        line={"color": "rgba(0,0,0,0)"}, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=future_index, y=bands[25], mode="lines",
        line={"color": "rgba(0,0,0,0)"}, fill="tonexty",
        fillcolor="rgba(125,211,245,0.15)", name="25–75%"))
    fig.add_trace(go.Scatter(x=future_index, y=bands[50], mode="lines",
        name="Median", line={"color": "#7dd3f5", "width": 2.5}))
    fig.update_layout(
        height=height, paper_bgcolor="#080c14", plot_bgcolor="#080c14",
        font={"family": "DM Mono, monospace", "color": "#6a8aaa", "size": 11},
        margin={"l": 10, "r": 10, "t": 36, "b": 10},
        legend={"orientation": "h", "y": 1.05, "x": 0, "bgcolor": "rgba(0,0,0,0)",
                "font": {"size": 11, "color": "#4a6a8a"}},
        title={"text": "Monte Carlo percentile cone",
               "font": {"family": "Syne, sans-serif", "size": 13, "color": "#2a4a6a"},
               "x": 0, "xanchor": "left"},
    )
    fig.update_xaxes(gridcolor="#0d1828", zeroline=False, linecolor="#0d1828",
                     tickfont={"family": "DM Mono, monospace", "size": 10})
    fig.update_yaxes(gridcolor="#0d1828", zeroline=False, linecolor="#0d1828",
                     tickfont={"family": "DM Mono, monospace", "size": 10}, title_text="")
    return fig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def available_tickers() -> list[str]:
    return sorted(p.stem for p in PROCESSED_DIR.glob("*.parquet") if p.stem != "VIX")

@st.cache_data
def load_processed_frame(ticker: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / f"{ticker}.parquet").sort_index()

@st.cache_resource
def load_model_bundle(ticker: str) -> dict | None:
    return load_bundle(ticker)

def estimate_drift(frame: pd.DataFrame, window: int = 504) -> float:
    return float(np.clip(frame["log_ret"].tail(window).mean() * 252, -0.20, 0.20))

def vol_colour(pred: float, current: float) -> str:
    if pred > current * 1.05: return "#f87171"
    if pred < current * 0.95: return "#34d399"
    return "#7dd3f5"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<div class="brand-dot"></div>'
        '<div><span>Vol Waves</span>'
        '<span class="brand-sub">Transformer · Monte Carlo · Risk</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    tickers = available_tickers()
    if not tickers:
        st.error("No processed parquet files found.")
        st.stop()

    portfolio_mode = st.toggle("Portfolio mode", value=False)
    if portfolio_mode:
        selected_tickers = st.multiselect("Tickers", tickers,
            default=tickers[:2] if len(tickers) >= 2 else tickers)
        if not selected_tickers:
            st.warning("Select at least one ticker.")
            selected_tickers = tickers[:1]
        ticker = selected_tickers[0]
    else:
        selected_tickers = None
        ticker = st.selectbox("Ticker", tickers)

    st.markdown("---")
    horizon = st.slider("Horizon (days)", 5, 63, 21)
    mode    = st.radio("Mode", ["AI vol", "Regime switch", "GBM baseline"])
    n_paths = st.select_slider("Paths", [5_000, 10_000], value=10_000)
    seed    = st.number_input("Random seed", min_value=0, value=42, step=1)
    st.caption("Fix seed + paths for fair mode comparisons.")
    st.markdown("---")
    use_live = st.toggle("Live price (yfinance)", value=False)
    if use_live:
        st.caption("Fetches today's close. Model still uses parquet features — only S₀ changes.")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
frame  = load_processed_frame(ticker)
bundle = load_model_bundle(ticker)

if bundle is None:
    st.warning("No checkpoint found — running GBM baseline only.")
    mode = "GBM baseline"

feature_columns = list(bundle["feature_columns"]) if bundle else VolDataset.FEATS
lookback        = int(bundle["lookback"]) if bundle else 63
model_obj       = bundle["model"] if bundle else None

if len(frame) < lookback + horizon:
    st.error("Processed data is too short.")
    st.stop()

S0_parquet = float(frame["Close"].iloc[-1])
if use_live:
    try:
        ld = yf.download(ticker, period="5d", progress=False, auto_adjust=True)
        if not ld.empty:
            # yfinance ≥0.2 returns MultiIndex columns: (field, ticker) or (ticker, field)
            if isinstance(ld.columns, pd.MultiIndex):
                # Flatten: keep whichever level contains "Close"
                for level in range(ld.columns.nlevels):
                    labels = [str(c[level]) for c in ld.columns]
                    if "Close" in labels:
                        ld.columns = labels
                        break
                else:
                    # fallback: just take first level
                    ld.columns = [c[0] for c in ld.columns]
            # Drop rows where Close is NaN (can happen on partial trading days)
            close_series = ld["Close"].dropna()
            if len(close_series) == 0:
                raise ValueError("Close column is all NaN after dropna")
            S0 = float(close_series.iloc[-1])
            st.sidebar.success(f"Live: **{S0:.2f}**  |  Parquet end: {S0_parquet:.2f}")
        else:
            S0 = S0_parquet
            st.sidebar.warning("yfinance returned no data — using parquet price.")
    except Exception as exc:
        S0 = S0_parquet
        st.sidebar.warning(f"Live fetch failed ({exc}) — using parquet price.")
else:
    S0 = S0_parquet

current_vol  = float(frame["rvol_21"].iloc[-1])
mu           = estimate_drift(frame)
regime_specs = regime_parameters(sigma_baseline=current_vol)

if model_obj is not None:
    predicted_vol, regime_probs = infer_latest(bundle, frame)
else:
    predicted_vol = current_vol
    regime_probs  = np.array([0.2, 0.6, 0.2], dtype=float)


# ---------------------------------------------------------------------------
# Three.js header (single-ticker only)
# ---------------------------------------------------------------------------
if not portfolio_mode:
    threejs_header(float(regime_probs[2]), predicted_vol)


# ---------------------------------------------------------------------------
# Render one ticker
# ---------------------------------------------------------------------------
def render_single_ticker(
    ticker_label: str, S0: float, predicted_vol: float, current_vol: float,
    mu: float, regime_probs: np.ndarray, regime_specs: dict,
    frame: pd.DataFrame, bundle: dict | None, lookback: int,
    horizon: int, n_paths: int, seed: int, mode: str, compact: bool = False,
) -> dict:

    if mode == "AI vol":
        sigma_curve = forecast_sigma_curve(predicted_vol, horizon=horizon, current_annualised=current_vol)
        paths = ai_vol_paths(S0=S0, mu=mu, sigma_vec=sigma_curve, n=n_paths, seed=int(seed))
    elif mode == "Regime switch":
        paths = regime_paths(S0=S0, reg_probs=regime_probs, T=horizon, n=n_paths,
                             seed=int(seed), sigma_baseline=current_vol)
    else:
        paths = gbm_paths(S0=S0, mu=mu, sigma=current_vol, T=horizon, n=n_paths, seed=int(seed))

    bands   = percentile_bands(paths)
    metrics = risk_metrics(paths)

    raw_history  = frame["Close"].tail(lookback)
    scale        = S0 / float(raw_history.iloc[-1])
    history      = raw_history * scale
    future_index = pd.bdate_range(start=history.index[-1], periods=horizon + 1)
    all_profitable = metrics.get("all_profitable", False)

    vc = vol_colour(predicted_vol, current_vol)
    vol_arrow = "↑" if predicted_vol > current_vol * 1.05 else ("↓" if predicted_vol < current_vol * 0.95 else "→")
    dominant = int(np.argmax(regime_probs))
    regime_cls = ["regime-low", "regime-normal", "regime-stress"][dominant]

    if not compact:
        if n_paths < 5_000:
            st.warning(f"Low path count ({n_paths:,}). Use ≥ 5,000 for stable tail estimates.", icon="⚠️")
        if all_profitable:
            st.warning("All paths ended above spot. VaR/CVaR = 0%. Try a longer horizon.", icon="⚠️")

        st.markdown(
            f'<div style="display:flex;align-items:center;gap:12px;margin-bottom:18px;">'
            f'<span class="{regime_cls}">{REGIME_LABELS[dominant]} vol regime</span>'
            f'<span style="font-family:\'DM Mono\',monospace;font-size:12px;color:#4a6a8a;">'
            f'Pred vol <span style="color:{vc};font-weight:500;">{predicted_vol:.1%} {vol_arrow}</span>'
            f'&nbsp;&nbsp;Current {current_vol:.1%}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Spot", f"{S0:.2f}")
        c2.metric("Pred vol", f"{predicted_vol:.2%}", f"{predicted_vol - current_vol:+.2%}")
        c3.metric("Expected return", f"{metrics['expected_ret']:.2%}")
        c4.metric("Prob. of loss", f"{metrics['prob_loss']:.1%}")
        c5.metric("VaR 95%", "—" if all_profitable else f"{metrics['VaR']:.2%}")

        st.markdown('<div class="vol-divider"></div>', unsafe_allow_html=True)

        left, right = st.columns([2.4, 1])
        with left:
            st.plotly_chart(make_fan_chart(history, future_index, bands), use_container_width=True)

        with right:
            st.subheader("Risk snapshot")
            st.metric("CVaR 95%", "—" if all_profitable else f"{metrics['CVaR']:.2%}")
            st.metric("P5 terminal", f"${metrics['p5']:.2f}")
            st.metric("Median terminal", f"${metrics['p50']:.2f}")
            st.metric("P95 terminal", f"${metrics['p95']:.2f}")

            st.markdown('<div class="vol-divider"></div>', unsafe_allow_html=True)
            st.subheader("Regime probs")

            for i, label in enumerate(REGIME_LABELS.values()):
                prob    = float(regime_probs[i])
                bar_col = ["#34d399", "#7dd3f5", "#f87171"][i]
                bar_w   = int(prob * 100)
                st.markdown(
                    f'<div style="margin-bottom:12px;">'
                    f'<div style="display:flex;justify-content:space-between;'
                    f'font-family:\'DM Mono\',monospace;font-size:11px;color:#4a6a8a;margin-bottom:5px;">'
                    f'<span>{label}</span>'
                    f'<span style="color:{bar_col};">{prob:.1%}</span></div>'
                    f'<div style="height:4px;background:#0d1828;border-radius:2px;">'
                    f'<div style="height:4px;width:{bar_w}%;background:{bar_col};border-radius:2px;"></div>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

            st.markdown(
                '<div style="margin-top:14px;padding:10px 12px;background:#0a1520;'
                'border:1px solid #1a2d40;border-radius:8px;">'
                '<div style="font-family:\'DM Mono\',monospace;font-size:10px;color:#2a4a6a;'
                'text-transform:uppercase;letter-spacing:0.1em;margin-bottom:8px;">Regime vol scale</div>'
                + "".join([
                    f'<div style="font-family:\'DM Mono\',monospace;font-size:11px;color:#4a6a8a;padding:2px 0;">'
                    f'{REGIME_LABELS[i]}: <span style="color:{["#34d399","#7dd3f5","#f87171"][i]};">'
                    f'{regime_specs[i]["annualised_vol"]:.1%}</span></div>'
                    for i in range(3)
                ])
                + '</div>',
                unsafe_allow_html=True,
            )

        with st.expander("Model details", expanded=False):
            st.json({
                "mode": mode,
                "checkpoint": bundle["path"] if bundle else None,
                "lookback": lookback,
                "features": list(bundle["feature_columns"]) if bundle else [],
                "drift_mu": round(mu, 5),
                "holdout_metrics": bundle["metrics"] if bundle else {},
            })

    else:
        st.metric("Spot", f"{S0:.2f}")
        st.metric("Pred vol", f"{predicted_vol:.2%}", f"{predicted_vol - current_vol:+.2%}")
        st.metric("E[ret]", f"{metrics['expected_ret']:.2%}")
        st.metric("P(loss)", f"{metrics['prob_loss']:.1%}")
        fig = make_fan_chart(history, future_index, bands, compact=True)
        fig.update_layout(title=f"{ticker_label} · {horizon}d", height=260,
                          margin={"t": 32, "b": 8, "l": 8, "r": 8})
        st.plotly_chart(fig, use_container_width=True)

    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if not portfolio_mode:
    render_single_ticker(
        ticker_label=ticker, S0=S0, predicted_vol=predicted_vol,
        current_vol=current_vol, mu=mu, regime_probs=regime_probs,
        regime_specs=regime_specs, frame=frame, bundle=bundle,
        lookback=lookback, horizon=horizon, n_paths=n_paths,
        seed=seed, mode=mode, compact=False,
    )
else:
    st.subheader("Portfolio overview")
    st.caption("Each ticker simulated independently. Equal-weight return shown below.")

    port_cols = st.columns(len(selected_tickers))
    combined_exp_rets: list[float] = []

    for col, t in zip(port_cols, selected_tickers):
        t_frame  = load_processed_frame(t)
        t_bundle = load_model_bundle(t)
        t_lkb    = int(t_bundle["lookback"]) if t_bundle else 63
        t_S0_p   = float(t_frame["Close"].iloc[-1])

        if use_live:
            try:
                tl = yf.download(t, period="5d", progress=False, auto_adjust=True)
                if not tl.empty:
                    if isinstance(tl.columns, pd.MultiIndex):
                        for level in range(tl.columns.nlevels):
                            labels = [str(c[level]) for c in tl.columns]
                            if "Close" in labels:
                                tl.columns = labels
                                break
                        else:
                            tl.columns = [c[0] for c in tl.columns]
                    close_series = tl["Close"].dropna()
                    t_S0 = float(close_series.iloc[-1]) if len(close_series) > 0 else t_S0_p
                else:
                    t_S0 = t_S0_p
            except Exception:
                t_S0 = t_S0_p
        else:
            t_S0 = t_S0_p

        t_vol  = float(t_frame["rvol_21"].iloc[-1])
        t_mu   = estimate_drift(t_frame)
        t_rs   = regime_parameters(sigma_baseline=t_vol)

        if t_bundle is not None:
            t_pv, t_rp = infer_latest(t_bundle, t_frame)
        else:
            t_pv = t_vol
            t_rp = np.array([0.2, 0.6, 0.2], dtype=float)

        with col:
            dominant = int(np.argmax(t_rp))
            badge_cls = ["regime-low", "regime-normal", "regime-stress"][dominant]
            st.markdown(
                f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;">'
                f'<span style="font-family:\'Syne\',sans-serif;font-weight:700;'
                f'font-size:16px;color:#e8f2ff;">{t}</span>'
                f'<span class="{badge_cls}">{REGIME_LABELS[dominant]}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            t_metrics = render_single_ticker(
                ticker_label=t, S0=t_S0, predicted_vol=t_pv,
                current_vol=t_vol, mu=t_mu, regime_probs=t_rp,
                regime_specs=t_rs, frame=t_frame, bundle=t_bundle,
                lookback=t_lkb, horizon=horizon, n_paths=n_paths,
                seed=seed, mode=mode, compact=True,
            )
            combined_exp_rets.append(t_metrics["expected_ret"])

    if combined_exp_rets:
        eq = float(np.mean(combined_exp_rets))
        col = "#34d399" if eq > 0 else "#f87171"
        st.markdown(
            f'<div style="margin-top:20px;padding:14px 20px;background:#0a1520;'
            f'border:1px solid #1a2d40;border-radius:10px;'
            f'font-family:\'DM Mono\',monospace;font-size:13px;color:#4a6a8a;">'
            f'Equal-weight expected return over {horizon} days: '
            f'<span style="color:{col};font-weight:500;">{eq:.2%}</span></div>',
            unsafe_allow_html=True,
        )
