"""LungSound AI - clinical-style Streamlit dashboard with an animated 3D lung.

Connects to the outputs of the two notebooks:
  LungSound_AI.ipynb            -> lungsound_model.pt / lungsound_model.py / results.json / figures/ / demo_samples/
  LungSound_Demo_and_Slides.ipynb -> same outputs folder

Run:  LUNGSOUND_OUT=/path/to/outputs streamlit run streamlit_app.py
"""
import os, sys, io, json, glob, html, time, subprocess, tempfile, importlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.ndimage import uniform_filter1d
from scipy.signal import spectrogram as sp_spectrogram
import streamlit as st

st.set_page_config(page_title="LungSound AI - Clinical Dashboard", page_icon="🫁",
                   layout="wide", initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------- constants
CLASSES = ["inhalation", "exhalation", "CAS", "DAS"]
PRETTY = {"inhalation": "Inhalation", "exhalation": "Exhalation",
          "CAS": "CAS (wheeze-like)", "DAS": "DAS (crackle-like)"}
COLORS = {"inhalation": "#1b6ca8", "exhalation": "#1f9d6b", "CAS": "#e9892b", "DAS": "#d64550"}
SR_DEFAULT, HOP_DEFAULT, N_FFT_DEFAULT = 4000, 128, 256
DISCLAIMER = ("Educational research prototype - **not a medical device and not a diagnosis**. "
              "Results must be interpreted by a qualified clinician.")

# ----------------------------------------------------------------------------- compat helpers
def _stretch():
    """width='stretch' on new Streamlit, use_container_width on older ones."""
    try:
        from packaging.version import Version
        return {"width": "stretch"} if Version(st.__version__) >= Version("1.50.0") else {"use_container_width": True}
    except Exception:
        return {"use_container_width": True}

STRETCH = _stretch()

def show_plot(fig, **kw):
    return st.plotly_chart(fig, config={"displaylogo": False}, **STRETCH, **kw)

def show_df(df, **kw):
    return st.dataframe(df, hide_index=True, **STRETCH, **kw)

# ----------------------------------------------------------------------------- styling
st.markdown("""
<style>
#MainMenu, footer {visibility:hidden;}
.block-container {padding-top: 1.1rem; max-width: 1500px;}
.hero {background: linear-gradient(110deg,#0a2540 0%,#0d4a6b 55%,#0e7c86 100%); color:#fff; border-radius:18px;
       padding: 20px 28px; display:flex; align-items:center; justify-content:space-between; gap:20px;
       box-shadow: 0 6px 22px rgba(10,37,64,.25); margin-bottom: 14px; overflow:hidden;}
.hero .brand {font-size: 1.9rem; font-weight: 800; letter-spacing:.2px;}
.hero .sub {opacity:.88; margin-top:4px; font-size:.98rem;}
.pill {display:inline-block; font-size:.68rem; font-weight:700; letter-spacing:.6px; text-transform:uppercase;
       background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.35); padding:3px 10px; border-radius:99px; margin-left:10px; vertical-align:middle;}
.ecg {flex:0 0 380px; height:70px; opacity:.95}
.ecg path {stroke:#7ff3e3; stroke-width:2.4; fill:none; stroke-dasharray: 900; stroke-dashoffset: 900; animation: dash 3.2s linear infinite; filter: drop-shadow(0 0 4px #4de1d0);}
@keyframes dash {to {stroke-dashoffset: 0;}}
.card {background:#fff; border:1px solid #dbe7ef; border-radius:16px; padding:16px 18px; box-shadow:0 2px 10px rgba(16,50,79,.05);}
.kpi {background:#fff; border:1px solid #dbe7ef; border-left:6px solid var(--c,#0e7c86); border-radius:14px; padding:12px 16px; height:100%;}
.kpi .l {font-size:.72rem; color:#6b7f93; text-transform:uppercase; letter-spacing:.7px; font-weight:700;}
.kpi .v {font-size:1.75rem; font-weight:800; color:#16324f; line-height:1.15;}
.kpi .s {font-size:.78rem; color:#6b7f93;}
.chip {display:inline-block; padding:4px 12px; border-radius:99px; font-size:.8rem; font-weight:700; margin:2px 6px 2px 0;}
.chip.ok {background:#e3f6ee; color:#157a52;} .chip.warn {background:#fff1dc; color:#a8630c;}
.chip.bad {background:#fde6e8; color:#b02a37;} .chip.info {background:#e3eefa; color:#1b5a8e;}
.status {border-radius:14px; padding:14px 18px; font-weight:600; border:1px solid;}
.status.ok {background:#eaf8f1; border-color:#bfe8d3; color:#146944;}
.status.warn {background:#fff6e8; border-color:#f4d9a8; color:#8d5209;}
.status.bad {background:#fdeef0; border-color:#f3c3c8; color:#9a2230;}
.banner {background:#fff6e8; border:1px dashed #e9a23b; color:#8d5209; padding:10px 14px; border-radius:12px; margin-bottom:10px; font-weight:600;}
.small {font-size:.8rem; color:#6b7f93;}
.live {background:#0b2236; color:#d8ecff; border-radius:14px; padding:14px 16px; border:1px solid #17405f;}
.live .t {font-size:2rem; font-weight:800; color:#7ff3e3; font-family: ui-monospace, Menlo, monospace;}
h1,h2,h3 {color:#16324f;}
section[data-testid="stSidebar"] {background:#ffffff; border-right:1px solid #dbe7ef;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div>
    <div class="brand">🫁 LungSound AI <span class="pill">Auscultation Analysis · Research Prototype</span></div>
    <div class="sub">Automatic detection of breathing phases and abnormal lung sounds, visualised on a 3D lung model.</div>
  </div>
  <svg class="ecg" viewBox="0 0 380 70" preserveAspectRatio="none">
    <path d="M0 38 L60 38 L72 38 L80 18 L90 58 L100 6 L110 52 L118 38 L170 38 L182 38 L190 24 L200 50 L208 38 L260 38 L272 38 L280 14 L290 60 L300 4 L310 50 L318 38 L380 38"/>
  </svg>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- locating + loading the model
def find_out_dir():
    here = Path(__file__).resolve().parent
    cands = [os.environ.get("LUNGSOUND_OUT"), str(here / "outputs"), str(here),
             "./outputs", "./LungSoundAI/outputs", "/content/drive/MyDrive/LungSoundAI/outputs"]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "lungsound_model.pt")):
            return os.path.abspath(c)
    return os.environ.get("LUNGSOUND_OUT") or str(here / "outputs")


@st.cache_resource(show_spinner="Loading model...")
def load_everything(out_dir):
    out_dir = os.path.abspath(out_dir)
    if out_dir not in sys.path:
        sys.path.insert(0, out_dir)
    mod = sys.modules.get("lungsound_model")
    if mod is not None and os.path.dirname(os.path.abspath(getattr(mod, "__file__", ""))) != out_dir:
        del sys.modules["lungsound_model"]
    mod = importlib.import_module("lungsound_model")
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = mod.load_model(os.path.join(out_dir, "lungsound_model.pt"), device)
    return mod, model, device


@st.cache_data(show_spinner=False)
def load_results(out_dir):
    p = os.path.join(out_dir, "results.json")
    return json.load(open(p)) if os.path.exists(p) else None

# ----------------------------------------------------------------------------- audio / analysis helpers
def to_wav_ffmpeg(path, sr):
    out = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
    r = subprocess.run(["ffmpeg", "-y", "-i", path, "-ac", "1", "-ar", str(sr), out], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("Could not read this audio file - please upload a WAV file.")
    return out


def run_model(mod, model, device, path):
    sr = getattr(mod, "SR", SR_DEFAULT)
    try:
        res = mod.analyze(path, model, device)
    except Exception:
        path = to_wav_ffmpeg(path, sr)          # fallback: mp3 / 24-bit / odd formats
        res = mod.analyze(path, model, device)
    x = mod.load_wav(path, fixed=False)
    return res, x


def events_to_probs(events, duration, fps):
    n = int(duration * fps) + 1
    P = np.zeros((len(CLASSES), n), np.float32)
    for e in events:
        c = CLASSES.index(e["type"])
        P[c, int(e["start"] * fps): int(e["end"] * fps) + 1] = 1.0
    return P


def synthetic_result(sr=SR_DEFAULT, dur=15.0):
    """UI-preview only: synthetic signal + hand-made events. NOT model output."""
    rng = np.random.default_rng(3)
    t = np.arange(int(sr * dur)) / sr
    x = 0.02 * rng.standard_normal(len(t))
    events = []
    for k in range(4):
        a = k * 3.7 + 0.3
        events.append({"type": "inhalation", "start": round(a, 3), "end": round(a + 1.3, 3)})
        events.append({"type": "exhalation", "start": round(a + 1.7, 3), "end": round(a + 3.0, 3)})
    events.append({"type": "CAS", "start": 6.2, "end": 7.4})
    events += [{"type": "DAS", "start": 10.3, "end": 10.55}, {"type": "DAS", "start": 10.9, "end": 11.15}]
    for e in events:
        m = (t >= e["start"]) & (t <= e["end"])
        env = np.sin(np.pi * (t[m] - e["start"]) / (e["end"] - e["start"])) ** 2
        x[m] += env * 0.25 * rng.standard_normal(m.sum()) * (1.0 if e["type"] in ("inhalation", "exhalation") else 0.4)
        if e["type"] == "CAS":
            x[m] += env * 0.35 * np.sin(2 * np.pi * 420 * t[m])
        if e["type"] == "DAS":
            x[m] += env * 0.5 * rng.standard_normal(m.sum())
    x = (x / (np.abs(x).max() + 1e-8)).astype(np.float32)
    fps = sr / HOP_DEFAULT
    probs = uniform_filter1d(events_to_probs(events, dur, fps), 5, axis=1)
    return {"file": "synthetic_preview.wav", "duration": dur, "events": sorted(events, key=lambda e: e["start"]),
            "probs": probs, "synthetic": True}, x


def kpis_from(res):
    dur, ev = res["duration"], res["events"]
    tot = lambda n: sum(e["end"] - e["start"] for e in ev if e["type"] == n)
    n_in = sum(e["type"] == "inhalation" for e in ev)
    n_ex = sum(e["type"] == "exhalation" for e in ev)
    return {"duration": dur, "n_in": n_in, "n_ex": n_ex,
            "rate": (n_in / dur * 60) if dur > 0 else 0.0,
            "cas_s": tot("CAS"), "das_s": tot("DAS"),
            "cas_pct": 100 * tot("CAS") / dur if dur > 0 else 0.0,
            "das_pct": 100 * tot("DAS") / dur if dur > 0 else 0.0}


def lung_volume(probs, fps):
    """Relative lung volume 0..1 integrated from P(inhalation) - P(exhalation)."""
    if probs[0].max() < 0.2 and probs[1].max() < 0.2:
        return np.full(probs.shape[1], 0.5, np.float32)
    d = uniform_filter1d(probs[0] - probs[1], max(3, int(0.3 * fps)))
    v = np.cumsum(d) / fps
    v = v - uniform_filter1d(v, max(5, int(4 * fps)), mode="nearest")
    v = uniform_filter1d(v, max(3, int(0.25 * fps)))
    lo, hi = np.percentile(v, [2, 98])
    return np.clip((v - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)

# ----------------------------------------------------------------------------- analysis figure
def analysis_figure(x, res, sr, hop, nfft):
    dur = res["duration"]
    t = np.arange(len(x)) / sr
    step = max(1, len(x) // 6000)
    f, ts, S = sp_spectrogram(x, fs=sr, nperseg=nfft, noverlap=nfft - hop)
    Sdb = 10 * np.log10(S + 1e-10)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.035, row_heights=[0.2, 0.4, 0.4])
    fig.add_trace(go.Scatter(x=t[::step], y=x[::step], line=dict(color="#16324f", width=1), name="Waveform"), 1, 1)
    fig.add_trace(go.Heatmap(x=ts, y=f, z=Sdb, colorscale="Turbo", zmin=np.percentile(Sdb, 5), zmax=np.percentile(Sdb, 99.5),
                             showscale=False, name="Spectrogram"), 2, 1)
    probs = res.get("probs")
    fps = sr / hop
    for c, name in enumerate(CLASSES):
        if probs is not None:
            tt = np.arange(probs.shape[1]) / fps
            fig.add_trace(go.Scatter(x=tt, y=c + 0.08 + 0.84 * probs[c], mode="lines", line=dict(color=COLORS[name], width=1.2),
                                     hoverinfo="skip", showlegend=False), 3, 1)
        for e in res["events"]:
            if e["type"] == name:
                fig.add_shape(type="rect", x0=e["start"], x1=e["end"], y0=c + 0.08, y1=c + 0.92, row=3, col=1,
                              fillcolor=COLORS[name], opacity=0.45, line=dict(color=COLORS[name], width=1))
    fig.update_yaxes(title_text="Amp.", row=1, col=1)
    fig.update_yaxes(title_text="Hz", row=2, col=1)
    fig.update_yaxes(row=3, col=1, range=[0, 4], tickvals=[c + 0.5 for c in range(4)],
                     ticktext=[PRETTY[c] for c in CLASSES], showgrid=False)
    fig.update_xaxes(title_text="Time (s)", row=3, col=1, range=[0, max(dur, 1)])
    fig.update_layout(height=640, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                      plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font=dict(color="#16324f"))
    return fig

# ----------------------------------------------------------------------------- 3D lung geometry
def _smooth_max(a, b, k=0.01):
    return 0.5 * (a + b + np.sqrt((a - b) ** 2 + k))


@st.cache_data(show_spinner=False)
def build_geometry(nu=46, nv=60):
    rng = np.random.default_rng(7)
    u = np.linspace(0.03, np.pi - 0.03, nu)
    v = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    U, V = np.meshgrid(u, v, indexing="ij")
    ii, jj, kk = [], [], []
    for a in range(nu - 1):
        for b in range(nv):
            b2 = (b + 1) % nv
            p00, p01, p10, p11 = a * nv + b, a * nv + b2, (a + 1) * nv + b, (a + 1) * nv + b2
            ii += [p00, p01]; jj += [p10, p10]; kk += [p01, p11]
    lungs = []
    for side in (-1, 1):                      # -1: patient's RIGHT (viewer's left), +1: patient's LEFT
        sc = 1.0 if side == -1 else 0.92
        z = np.cos(U)
        r = np.sin(U)
        s = (1 - z) / 2
        prof = 0.46 + 0.54 * (s * s * (3 - 2 * s))
        xl = 0.60 * sc * prof * r * np.cos(V)
        y = 0.40 * sc * prof * r * np.sin(V) * (1 + 0.15 * s)
        zc = z * 1.0
        medial = 0.5 * (1 + np.tanh(4 * (-side * np.cos(V))))
        xl = xl * (1 - 0.42 * medial)
        if side == 1:                                   # cardiac notch
            xl = xl + side * 0.24 * np.exp(-((zc + 0.12) / 0.30) ** 2) * medial * r
        base = -0.86 + 0.30 * ((xl / 0.6) ** 2 + (y / 0.40) ** 2) * 0.5
        zc = _smooth_max(zc, base, 0.012)
        yn = y / 0.40
        g = np.exp(-((zc - (0.02 - 0.55 * yn)) / 0.05) ** 2)            # oblique fissure
        if side == -1:
            g = g + np.exp(-((zc - 0.34) / 0.035) ** 2) * (yn < 0)      # horizontal fissure (right lung only)
        bump = 0.010 * np.sin(9 * U + 3 * V) * np.sin(7 * V - 2 * U) + 0.006 * np.sin(17 * U) * np.cos(13 * V)
        f = 1 - 0.045 * np.clip(g, 0, 1) + bump
        X = side * 0.74 + xl * f
        Y = y * f
        Z = zc * f * 0.5 + zc * 0.5
        zone = np.clip((1 - zc) / 2, 0, 1) ** 1.3
        speck = (rng.random(U.shape) > 0.965).astype(np.float32)
        lungs.append(dict(x=X.ravel(), y=Y.ravel(), z=Z.ravel(), i=np.array(ii), j=np.array(jj), k=np.array(kk),
                          zone=zone.ravel(), speck=speck.ravel()))
    # bronchial tree
    segs = [[] for _ in range(6)]                  # per level
    segs[0].append(((0, 0, 1.50), (0, 0, 0.98)))   # trachea
    def branch(p, d, ln, lvl, cx):
        if lvl >= 6:
            return
        q = p + d * ln
        if (((q[0] - cx) / 0.56) ** 2 + (q[1] / 0.34) ** 2 + ((q[2] - 0.0) / 0.92) ** 2) > 1 and lvl > 1:
            return
        segs[lvl].append((tuple(p), tuple(q)))
        perp = np.cross(d, rng.normal(size=3)); perp /= (np.linalg.norm(perp) + 1e-9)
        for sgn in (1, -1):
            nd = d + sgn * 0.85 * perp + np.array([0, 0, -0.25])
            nd /= np.linalg.norm(nd)
            branch(q, nd, ln * 0.74, lvl + 1, cx)
    for side in (-1, 1):
        cx = side * 0.74
        carina = np.array([0, 0, 0.98])
        hilum = np.array([side * 0.44, 0.02, 0.52])
        segs[1].append((tuple(carina), tuple(hilum)))
        d0 = np.array([side * 0.35, 0.0, -0.9]); d0 /= np.linalg.norm(d0)
        branch(hilum, d0, 0.50, 2, cx)
    br = [np.array(s_) for s_ in segs if len(s_)]
    # ribs
    ribs = []
    for kz in range(9):
        zk = 0.95 - kz * 0.2
        th = np.linspace(0, 2 * np.pi, 120)
        rx = 1.48 - 0.12 * abs(kz - 3) / 3
        xr, yr = rx * np.cos(th), 0.62 * np.sin(th)
        zr = zk - 0.07 * (1 + np.sin(th))
        keep = ~((np.abs(xr) < 0.10) & (yr < 0))
        xr, yr, zr = xr.astype(float), yr.astype(float), zr.astype(float)
        xr[~keep] = np.nan; yr[~keep] = np.nan; zr[~keep] = np.nan
        ribs.append((xr, yr, zr))
    return {"lungs": lungs, "bronchi": br, "ribs": ribs}


SITES = {  # (side, z, y-sign)
    "Right upper": (-1, 0.55), "Right middle": (-1, 0.05), "Right lower": (-1, -0.45),
    "Left upper": (1, 0.55), "Left middle": (1, 0.05), "Left lower": (1, -0.45)}


def lung_figure(vol, cas, das, site=None, view="Anterior", show_ribs=True, height=600):
    G = build_geometry()
    sxy, sz = 1 + 0.07 * (vol - 0.5), 1 + 0.12 * (vol - 0.5)
    T = lambda X, Y, Z: (X * sxy, Y * sxy, (Z - 0.1) * sz + 0.1)
    fig = go.Figure()
    cs = [[0, "#eab0b8"], [0.35, "#e5808c"], [0.7, "#cf3d4c"], [1, "#8f0f1e"]]
    for L in G["lungs"]:
        X, Y, Z = T(L["x"], L["y"], L["z"])
        inten = np.clip(das * (0.22 + 0.55 * L["zone"] + 0.4 * L["speck"]), 0, 1)
        fig.add_trace(go.Mesh3d(x=X, y=Y, z=Z, i=L["i"], j=L["j"], k=L["k"], intensity=inten, cmin=0, cmax=1,
                                colorscale=cs, showscale=False, opacity=0.62, hoverinfo="skip",
                                lighting=dict(ambient=0.55, diffuse=0.85, specular=0.45, roughness=0.45, fresnel=0.25),
                                lightposition=dict(x=0, y=-3, z=4)))
    base_col, act_col = "#9ec3e6", "#ffb02e"
    widths = [9, 7, 5, 3.6, 2.6, 1.8]
    for lvl, seg in enumerate(G["bronchi"]):
        xs, ys, zs = [], [], []
        for p, q in seg:
            xs += [p[0], q[0], None]; ys += [p[1], q[1], None]; zs += [p[2], q[2], None]
        xs, ys, zs = (np.array([np.nan if v is None else v for v in a], float) for a in (xs, ys, zs))
        X, Y, Z = T(xs, ys, zs)
        if cas:
            fig.add_trace(go.Scatter3d(x=X, y=Y, z=Z, mode="lines", line=dict(color="rgba(255,176,46,0.28)", width=widths[min(lvl, 5)] + 8),
                                       hoverinfo="skip"))
        fig.add_trace(go.Scatter3d(x=X, y=Y, z=Z, mode="lines", line=dict(color=act_col if cas else base_col, width=widths[min(lvl, 5)]),
                                   hoverinfo="skip"))
    if show_ribs:
        for xr, yr, zr in G["ribs"]:
            X, Y, Z = T(xr, yr, zr)
            fig.add_trace(go.Scatter3d(x=X, y=Y, z=Z, mode="lines", line=dict(color="rgba(190,210,230,0.28)", width=3), hoverinfo="skip"))
    if site in SITES:
        sd, zz = SITES[site]
        yy = -0.56 if view == "Anterior" else 0.56
        X, Y, Z = T(np.array([sd * 0.74]), np.array([yy]), np.array([zz]))
        fig.add_trace(go.Scatter3d(x=X, y=Y, z=Z, mode="markers+text", text=["Stethoscope"], textposition="top center",
                                   textfont=dict(color="#7ff3e3", size=12),
                                   marker=dict(size=9, color="#7ff3e3", symbol="diamond", line=dict(color="#fff", width=2)),
                                   hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=[-1.35, 1.35], y=[0, 0], z=[1.35, 1.35], mode="text", text=["R", "L"],
                               textfont=dict(color="#9fc4e6", size=20), hoverinfo="skip"))
    eye = dict(x=0.0, y=-2.5 if view == "Anterior" else 2.5, z=0.55)
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, uirevision=view,
        paper_bgcolor="#071a2b",
        scene=dict(xaxis=dict(visible=False, range=[-1.9, 1.9]), yaxis=dict(visible=False, range=[-0.95, 0.95]),
                   zaxis=dict(visible=False, range=[-1.3, 1.9]), aspectmode="manual", aspectratio=dict(x=3.8, y=1.9, z=3.2),
                   bgcolor="#071a2b", camera=dict(eye=eye, up=dict(x=0, y=0, z=1))))
    return fig


def volume_figure(vol, fps, t_now):
    tt = np.arange(len(vol)) / fps
    fig = go.Figure(go.Scatter(x=tt, y=vol, fill="tozeroy", line=dict(color="#1b6ca8", width=2), fillcolor="rgba(27,108,168,.15)"))
    fig.add_vline(x=t_now, line=dict(color="#d64550", width=2))
    fig.update_layout(height=150, margin=dict(l=10, r=10, t=22, b=24), title=dict(text="Estimated relative lung volume", font=dict(size=12)),
                      yaxis=dict(range=[0, 1.05], showticklabels=False), xaxis=dict(title="s"), plot_bgcolor="#fff", paper_bgcolor="#fff",
                      font=dict(color="#16324f"))
    return fig

# ----------------------------------------------------------------------------- small UI helpers
def kpi(label, value, sub="", color="#0e7c86"):
    return f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def chip(text, kind):
    return f'<span class="chip {kind}">{text}</span>'


def findings(k):
    notes, level = [], "ok"
    if k["das_s"] > 0:
        notes.append(f"Discontinuous sounds (crackle-like, DAS) detected - {k['das_pct']:.0f}% of the recording.")
        level = "warn" if k["das_pct"] < 15 else "bad"
    if k["cas_s"] > 0:
        notes.append(f"Continuous sounds (wheeze-like, CAS) detected - {k['cas_pct']:.0f}% of the recording.")
        level = "bad" if (k["cas_pct"] >= 15 or level == "bad") else "warn"
    if not notes:
        notes.append("No abnormal (adventitious) sounds were detected in this recording.")
    if k["n_in"] == 0:
        notes.append("No complete breathing cycle was detected - check recording quality or placement.")
        level = "warn" if level == "ok" else level
    return level, notes


def html_report(meta, k, res, level, notes):
    rows = "".join(f"<tr><td>{html.escape(PRETTY[e['type']])}</td><td>{e['start']}</td><td>{e['end']}</td><td>{e['end']-e['start']:.2f}</td></tr>"
                   for e in res["events"])
    return f"""<html><head><meta charset="utf-8"><title>LungSound AI report</title>
<style>body{{font-family:Arial;margin:32px;color:#16324f}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccd;padding:6px 12px}}
th{{background:#e8f1f8}}.n{{color:#8d5209}}</style></head><body>
<h1>LungSound AI - Auscultation report</h1>
<p><b>Patient / ID:</b> {html.escape(meta.get('pid') or '-')} &nbsp; <b>Age:</b> {meta.get('age')} &nbsp; <b>Sex:</b> {html.escape(meta.get('sex'))}
 &nbsp; <b>Site:</b> {html.escape(meta.get('site'))}</p>
<p><b>Recording:</b> {html.escape(res['file'])} ({k['duration']:.1f} s) &nbsp; <b>Generated:</b> {time.strftime('%Y-%m-%d %H:%M')}</p>
<h3>Summary</h3><ul><li>Breaths: {k['n_in']} inhalations / {k['n_ex']} exhalations (about {k['rate']:.0f}/min, estimate)</li>
<li>CAS: {k['cas_pct']:.0f}% &nbsp; DAS: {k['das_pct']:.0f}%</li>{''.join(f'<li>{html.escape(n)}</li>' for n in notes)}</ul>
<h3>Detected events</h3><table><tr><th>Sound</th><th>Start (s)</th><th>End (s)</th><th>Duration (s)</th></tr>{rows}</table>
<p class="n"><i>Educational research prototype - not a medical device and not a diagnosis.</i></p></body></html>"""

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ⚙️ Model connection")
    out_dir = st.text_input("Outputs folder", value=st.session_state.get("out_dir", find_out_dir()),
                            help="Folder produced by the training notebook (contains lungsound_model.pt, results.json, figures/, demo_samples/).")
    st.session_state["out_dir"] = out_dir
    model_ok, mod, model, device, err = False, None, None, "cpu", None
    if os.path.exists(os.path.join(out_dir, "lungsound_model.pt")) and os.path.exists(os.path.join(out_dir, "lungsound_model.py")):
        try:
            mod, model, device = load_everything(out_dir)
            model_ok = True
            st.markdown(chip(f"Model loaded · {device.upper()}", "ok"), unsafe_allow_html=True)
        except Exception as e:  # noqa
            err = str(e)
            st.markdown(chip("Model failed to load", "bad"), unsafe_allow_html=True)
            st.caption(err)
    else:
        st.markdown(chip("Model files not found", "warn"), unsafe_allow_html=True)
        st.caption("Run the training notebook first, then point this to its `outputs` folder.")
    preview = st.toggle("Interface preview (synthetic data)", value=not model_ok,
                        help="Shows the interface with a synthetic signal - NOT model output.")

    st.markdown("### 🧑‍⚕️ Patient (optional)")
    pid = st.text_input("Patient ID / alias", placeholder="e.g. P-0042 (no real names)")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", 0, 120, 45)
    sex = c2.selectbox("Sex", ["-", "Female", "Male", "Other"])
    site = st.selectbox("Auscultation site", list(SITES) + ["Not specified"], index=len(SITES))
    view_side = st.radio("Stethoscope position", ["Anterior", "Posterior"], horizontal=True)

    st.markdown("### 🎧 Recording")
    sample_dir = os.path.join(out_dir, "demo_samples")
    samples = sorted(glob.glob(os.path.join(sample_dir, "*.wav")))
    src = st.radio("Source", ["Demo sample", "Upload", "Record"], horizontal=True)
    audio_path, audio_name = None, None
    if src == "Demo sample":
        if samples:
            nm = st.selectbox("Sample", [os.path.basename(s) for s in samples])
            audio_path, audio_name = os.path.join(sample_dir, nm), nm
        else:
            st.caption("No demo_samples/ found in the outputs folder.")
    elif src == "Upload":
        up = st.file_uploader("Lung-sound recording", type=["wav", "mp3", "m4a", "flac", "ogg"])
        if up is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up.name).suffix)
            tmp.write(up.getvalue()); tmp.close()
            audio_path, audio_name = tmp.name, up.name
    else:
        if hasattr(st, "audio_input"):
            rec = st.audio_input("Record from microphone")
            if rec is not None:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
                tmp.write(rec.getvalue()); tmp.close()
                audio_path, audio_name = tmp.name, "microphone_recording.wav"
        else:
            st.caption("Update Streamlit to enable microphone recording.")
    if audio_path:
        st.audio(audio_path)
    go_btn = st.button("🔬 Analyze recording", type="primary", **STRETCH)
    st.caption("Audio is processed in this session only; nothing is stored.")

meta = {"pid": pid, "age": age, "sex": sex, "site": site}

# ----------------------------------------------------------------------------- run analysis
if go_btn:
    try:
        if model_ok and audio_path:
            with st.spinner("Analyzing lung sounds..."):
                res, x = run_model(mod, model, device, audio_path)
            res["file"] = audio_name or res.get("file", "recording.wav")
            if res.get("probs") is None:
                res["probs"] = events_to_probs(res["events"], res["duration"], getattr(mod, "SR", SR_DEFAULT) / getattr(mod, "HOP", HOP_DEFAULT))
            st.session_state["analysis"] = dict(res=res, x=x, meta=meta)
        elif preview:
            res, x = synthetic_result()
            st.session_state["analysis"] = dict(res=res, x=x, meta=meta)
        elif not model_ok:
            st.sidebar.error("Model not available - fix the outputs folder or enable the preview toggle.")
        else:
            st.sidebar.warning("Choose or upload a recording first.")
    except Exception as e:  # noqa
        st.sidebar.error(f"Analysis failed: {e}")

SR = getattr(mod, "SR", SR_DEFAULT) if mod else SR_DEFAULT
HOP = getattr(mod, "HOP", HOP_DEFAULT) if mod else HOP_DEFAULT
NFFT = getattr(mod, "N_FFT", N_FFT_DEFAULT) if mod else N_FFT_DEFAULT
FPS = SR / HOP
R = load_results(out_dir) if os.path.isdir(out_dir) else None

A = st.session_state.get("analysis")
tab_names = ["🧾 Overview", "📈 Signal & events", "🫁 3D lung", "📊 Model performance", "📄 Report"]
t_over, t_sig, t_3d, t_perf, t_rep = st.tabs(tab_names)

# ----------------------------------------------------------------------------- overview
with t_over:
    if not A:
        st.markdown(f'<div class="card"><b>Welcome.</b> Choose a recording in the sidebar and press <b>Analyze recording</b>. '
                    f'The model finds <i>when</i> each breath phase and abnormal sound happens, then the 3D lung animates them.<br>'
                    f'<span class="small">{DISCLAIMER}</span></div>', unsafe_allow_html=True)
        st.write("")
        show_plot(lung_figure(0.5, False, 0.0, site if site in SITES else None, view_side, True, 520))
    else:
        res, x = A["res"], A["x"]
        if res.get("synthetic"):
            st.markdown('<div class="banner">⚠️ Interface preview - this uses a synthetic signal, not the trained model.</div>', unsafe_allow_html=True)
        k = kpis_from(res)
        level, notes = findings(k)
        cols = st.columns(6)
        items = [("Duration", f"{k['duration']:.1f} s", res["file"][:26], "#16324f"),
                 ("Breathing rate", f"{k['rate']:.0f}/min", "estimate from inhalations", "#1b6ca8"),
                 ("Inhalations", k["n_in"], "detected", "#1b6ca8"),
                 ("Exhalations", k["n_ex"], "detected", "#1f9d6b"),
                 ("CAS (wheeze-like)", f"{k['cas_pct']:.0f}%", f"{k['cas_s']:.1f} s of recording", "#e9892b"),
                 ("DAS (crackle-like)", f"{k['das_pct']:.0f}%", f"{k['das_s']:.1f} s of recording", "#d64550")]
        for c, (l, v, s, col) in zip(cols, items):
            c.markdown(kpi(l, v, s, col), unsafe_allow_html=True)
        st.write("")
        a, b = st.columns([1.15, 1])
        with a:
            label = {"ok": "Screening indicator: no abnormal sounds", "warn": "Screening indicator: possible abnormal sounds",
                     "bad": "Screening indicator: abnormal sounds present"}[level]
            st.markdown(f'<div class="status {level}">{label}<br><span style="font-weight:500">' + "<br>".join("• " + n for n in notes) + "</span></div>",
                        unsafe_allow_html=True)
            st.markdown(f'<p class="small" style="margin-top:8px">{DISCLAIMER}</p>', unsafe_allow_html=True)
            st.markdown(chip("Patient: " + (pid or "-"), "info") + chip(f"Age {age}", "info") + chip(f"Site: {site}", "info"), unsafe_allow_html=True)
        with b:
            if True:
                vol = lung_volume(res["probs"], FPS)
                ev_dur = res["duration"]
                t_mid = float(np.argmax(vol)) / FPS if len(vol) else 0.0
                show_plot(lung_figure(float(vol[min(int(t_mid * FPS), len(vol) - 1)]), k["cas_s"] > 0, 1.0 if k["das_s"] > 0 else 0.0,
                                      site if site in SITES else None, view_side, True, 380))
                st.caption("Static preview - open the **3D lung** tab to play the animation synced to the detected events.")
        st.markdown("##### Detected events")
        df = pd.DataFrame([{"Sound": PRETTY[e["type"]], "Start (s)": e["start"], "End (s)": e["end"],
                            "Duration (s)": round(e["end"] - e["start"], 2)} for e in res["events"]])
        show_df(df)

# ----------------------------------------------------------------------------- signal
with t_sig:
    if not A:
        st.info("Run an analysis to see the waveform, spectrogram and event timeline.")
    else:
        st.markdown("Waveform · spectrogram · detected events (lines = model probability, boxes = events after thresholding).")
        show_plot(analysis_figure(A["x"], A["res"], SR, HOP, NFFT))

# ----------------------------------------------------------------------------- 3D lung
with t_3d:
    if not A:
        st.info("Run an analysis first - the 3D lungs then breathe with the detected inhalations/exhalations, "
                "bronchi glow amber during wheeze-like sounds (CAS) and lung tissue turns red during crackle-like sounds (DAS).")
        show_plot(lung_figure(0.5, False, 0.0, site if site in SITES else None, view_side, True, 560))
    else:
        res = A["res"]
        probs = res["probs"]
        vol = lung_volume(probs, FPS)
        dur = float(res["duration"])
        ev = res["events"]
        ctl1, ctl2, ctl3 = st.columns([3, 1, 1])
        t_now = ctl1.slider("Time position (s)", 0.0, float(round(dur, 1)), 0.0, 0.1, key=f"t3d_{res['file']}")
        ribs = ctl2.checkbox("Rib cage", True)
        play = ctl3.button("▶ Play animation")
        left, right = st.columns([3, 1.25])
        ph_fig, ph_panel, ph_vol = left.empty(), right.empty(), right.empty()

        def active_at(tt, name):
            return any(e["type"] == name and e["start"] <= tt <= e["end"] for e in ev)

        def render(tt):
            fi = min(int(tt * FPS), len(vol) - 1)
            ain, aex = active_at(tt, "inhalation"), active_at(tt, "exhalation")
            cas, das = active_at(tt, "CAS"), active_at(tt, "DAS")
            ph_fig.plotly_chart(lung_figure(float(vol[fi]), cas, 1.0 if das else 0.0, site if site in SITES else None,
                                            view_side, ribs, 600), config={"displaylogo": False}, **STRETCH)
            phase = "Inhalation ⬆" if ain else ("Exhalation ⬇" if aex else "Pause")
            chips = chip(phase, "info" if ain else ("ok" if aex else "info"))
            chips += chip("Wheeze-like sound (CAS)", "warn") if cas else chip("Airways clear", "ok")
            chips += chip("Crackle-like sound (DAS)", "bad") if das else chip("Tissue clear", "ok")
            ph_panel.markdown(f'<div class="live"><div class="t">{tt:5.1f} s</div><div style="margin:6px 0 10px">{chips}</div>'
                              f'<div class="small" style="color:#9fc4e6">Lungs scale with the estimated volume; amber airways = CAS; '
                              f'red tissue = DAS. Stethoscope site: {html.escape(site)}.</div></div>', unsafe_allow_html=True)
            ph_vol.plotly_chart(volume_figure(vol, FPS, tt), config={"displaylogo": False, "staticPlot": True}, **STRETCH)

        if play:
            for tt in np.arange(t_now, dur, 0.2):
                render(float(tt)); time.sleep(0.1)
        else:
            render(float(t_now))

# ----------------------------------------------------------------------------- performance
with t_perf:
    if not R:
        st.info("results.json was not found in the outputs folder (it is created by the training notebook).")
    else:
        test = R.get("test", {})
        macro = test.get("macro avg", {})
        cols = st.columns(5)
        for c, (l, v, s, col) in zip(cols, [
                ("Test macro-F1", f"{macro.get('f1', float('nan')):.2f}", "official test split", "#0e7c86"),
                ("Best val macro-F1", f"{R.get('best_val_macro_f1', float('nan')):.2f}", "model selection", "#1b6ca8"),
                ("Train / Val / Test", f"{R.get('n_train','?')} / {R.get('n_val','?')} / {R.get('n_test','?')}", "recordings", "#16324f"),
                ("Epochs run", R.get("epochs_run", "?"), "early stopping", "#1f9d6b"),
                ("Dataset", R.get("dataset", "HF_Lung_V1"), "15 s clips", "#e9892b")]):
            c.markdown(kpi(l, v, s, col), unsafe_allow_html=True)
        st.write("")
        rows = [{"Class": PRETTY.get(c, c), "Sensitivity": test[c].get("sensitivity"), "Specificity": test[c].get("specificity"),
                 "F1": test[c].get("f1"), "Threshold": R.get("thresholds", {}).get(c)} for c in CLASSES if c in test]
        if rows:
            d = pd.DataFrame(rows)
            l, r = st.columns([1, 1.2])
            with l:
                st.markdown("##### Per-class test performance (frame level)")
                show_df(d.round(3))
            with r:
                fig = go.Figure()
                for m, col in [("Sensitivity", "#1b6ca8"), ("Specificity", "#1f9d6b"), ("F1", "#e9892b")]:
                    fig.add_bar(x=d["Class"], y=d[m], name=m, marker_color=col)
                fig.update_layout(barmode="group", height=330, yaxis=dict(range=[0, 1]), margin=dict(l=10, r=10, t=10, b=10),
                                  plot_bgcolor="#fff", paper_bgcolor="#fff", font=dict(color="#16324f"),
                                  legend=dict(orientation="h", y=1.12))
                show_plot(fig)
        figs = sorted(glob.glob(os.path.join(out_dir, "figures", "*.png")))
        if figs:
            st.markdown("##### Figures from training / evaluation")
            gcols = st.columns(2)
            for n, p in enumerate(figs):
                with gcols[n % 2]:
                    st.image(p, caption=Path(p).stem.replace("_", " ").capitalize(), **STRETCH)

# ----------------------------------------------------------------------------- report
with t_rep:
    if not A:
        st.info("Run an analysis to generate a downloadable report.")
    else:
        res = A["res"]; k = kpis_from(res); level, notes = findings(k)
        st.markdown("Download the structured results (same format as `predictions.json`) or a printable report.")
        df = pd.DataFrame([{"type": e["type"], "start": e["start"], "end": e["end"], "duration": round(e["end"] - e["start"], 3)} for e in res["events"]])
        payload = {"file": res["file"], "duration": res["duration"], "events": res["events"], "summary": {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in k.items()}}
        c1, c2, c3 = st.columns(3)
        c1.download_button("⬇ Events (JSON)", json.dumps(payload, indent=2), "lungsound_events.json", "application/json", **STRETCH)
        c2.download_button("⬇ Events (CSV)", df.to_csv(index=False), "lungsound_events.csv", "text/csv", **STRETCH)
        c3.download_button("⬇ Report (HTML)", html_report(A["meta"], k, res, level, notes), "lungsound_report.html", "text/html", **STRETCH)
        st.markdown(f'<p class="small">{DISCLAIMER}</p>', unsafe_allow_html=True)
