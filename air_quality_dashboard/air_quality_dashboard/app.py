"""AIR QUALITY MONITORING & ANALYTICS DASHBOARD — SPKU vs LCS, Kelapa Gading, Jakarta.
Jalankan: streamlit run app.py
"""
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy import stats

from src import analysis as A
from src import data_processing as D
from src.data_processing import label, unit

st.set_page_config(page_title="Air Quality Dashboard – Kelapa Gading", page_icon="🌫️", layout="wide")

NAVY, BLUE, GREY, LIGHT = "#14213D", "#1F4E8C", "#6B7A90", "#E9EEF4"
SERIES = {"SPKU": NAVY, "LCS Raw": "#E07A2E", "LCS Valid": "#3A8DDE"}
FONT = "Plus Jakarta Sans, Segoe UI, Helvetica, Arial, sans-serif"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText {{ font-family: {FONT}; }}
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #E8EDF5 !important; }}
section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] [data-baseweb="select"] * {{ color: {NAVY} !important; }}
.block-container {{ padding-top: 1.6rem; max-width: 1400px; }}
.hero h1 {{ font-size: 2.05rem; font-weight: 800; letter-spacing: -.02em; color: {NAVY}; margin: 0; }}
.hero p {{ color: {GREY}; margin: .25rem 0 0; font-size: 1rem; }}
.hero .loc {{ color: {BLUE}; font-weight: 600; }}
.kpi {{ background: #fff; border: 1px solid #DCE3EC; border-radius: 10px; padding: .9rem 1rem; height: 100%; }}
.kpi .t {{ font-size: .8rem; color: {GREY}; font-weight: 600; }}
.kpi .v {{ font-size: 1.55rem; font-weight: 800; color: {NAVY}; line-height: 1.2; margin-top: .2rem; }}
.kpi .s {{ font-size: .78rem; color: {GREY}; margin-top: .15rem; }}
.status {{ border-radius: 12px; padding: 1.1rem 1.3rem; color: #fff; }}
.status .big {{ font-size: 2.1rem; font-weight: 800; line-height: 1.1; }}
.insight {{ background: #fff; border-left: 4px solid {BLUE}; border-radius: 6px; padding: .8rem 1rem;
            margin: .4rem 0 1rem; color: {NAVY}; font-size: .95rem; line-height: 1.55; }}
.insight.warn {{ border-left-color: #F28C28; }}
.insight.bad {{ border-left-color: #D7263D; }}
.insight.good {{ border-left-color: #2E9E5B; }}
.chip {{ display:inline-block; padding: .1rem .55rem; border-radius: 99px; color:#fff; font-size:.8rem; font-weight:700; }}
h2, h3 {{ color: {NAVY}; letter-spacing: -.01em; }}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers UI
EN_ID = {"Monday": "Senin", "Tuesday": "Selasa", "Wednesday": "Rabu", "Thursday": "Kamis", "Friday": "Jumat",
         "Saturday": "Sabtu", "Sunday": "Minggu", "Mon": "Sen", "Tue": "Sel", "Wed": "Rab", "Thu": "Kam",
         "Fri": "Jum", "Sat": "Sab", "Sun": "Min", "May": "Mei", "Aug": "Agu", "Oct": "Okt", "Dec": "Des"}


def loc(s):
    """Nama hari/bulan ke Bahasa Indonesia dan desimal pakai koma (kecuali 'PM2.5')."""
    s = re.sub(r"\b(" + "|".join(EN_ID) + r")\b", lambda m: EN_ID[m.group(1)], str(s))
    return re.sub(r"(?<!PM\d)(?<=\d)\.(?=\d)", ",", s)


def pname(p):
    return label(p).replace(" SPKU", "")


def kpi(col, title, value, sub=""):
    title, value, sub = loc(title), loc(value), loc(sub)
    col.markdown(f'<div class="kpi"><div class="t">{title}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def insight(text, kind=""):
    st.markdown(f'<div class="insight {kind}">{loc(text)}</div>', unsafe_allow_html=True)


def chip(cat):
    return f'<span class="chip" style="background:{A.CAT_COLORS.get(cat, GREY)}">{cat}</span>'


def style(fig, h=380, legend=True):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), font=dict(family=FONT, color=NAVY),
                      plot_bgcolor="#fff", paper_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0) if legend else None, showlegend=legend)
    fig.update_xaxes(gridcolor="#EEF1F5")
    fig.update_yaxes(gridcolor="#EEF1F5")
    return fig


def pm_bands(fig, ymax):
    """Latar kategori ISPU PM2.5 pada grafik."""
    bps = A.ISPU_BP["pm25_spku"]
    for (lo, hi), (_, name, color, _) in zip(zip(bps[:-1], bps[1:]), A.CATEGORIES):
        if lo > ymax:
            break
        fig.add_hrect(y0=lo, y1=min(hi, ymax * 1.05), fillcolor=color, opacity=.09, line_width=0,
                      annotation_text=name, annotation_position="top left",
                      annotation_font=dict(size=10, color=color))
    return fig


def fmt(v, d=1):
    return "–" if v is None or pd.isna(v) else f"{v:.{d}f}".replace(".", ",")


def pm_col(source, variant):
    return "pm25_spku" if source == "SPKU" else ("pm25_raw" if variant == "Raw" else "pm25_valid")


def env_cols(source, variant):
    return ("temp_spku", "rh_spku") if source == "SPKU" else ("temp_lcs", "rh_raw" if variant == "Raw" else "rh_valid")


# ------------------------------------------------------------------ data
DATA_DIR = Path(__file__).parent / "data"


@st.cache_data(show_spinner="Membaca dan membersihkan data…")
def load(file_bytes: bytes):
    sheets = D.load_raw(io.BytesIO(file_bytes))
    df, log = D.build_dataset(sheets)
    df = A.add_ispu(df)
    return sheets, df, log


st.sidebar.markdown("### 🌫️ AQ Dashboard\nKelapa Gading, Jakarta")
up = st.sidebar.file_uploader("Ganti file Excel (opsional)", type=["xlsx"])
if up is not None:
    raw_bytes = up.getvalue()
else:
    files = sorted(DATA_DIR.glob("*.xlsx"))
    if not files:
        st.error("Letakkan file Excel di folder `data/` atau unggah lewat sidebar.")
        st.stop()
    raw_bytes = files[0].read_bytes()
sheets, DF_ALL, CLEAN_LOG = load(raw_bytes)

PAGES = ["Overview Kualitas Udara", "Analisis Polutan", "Perbandingan SPKU vs LCS", "Pola Lingkungan",
         "Analisis Statistik", "Informasi & Rekomendasi", "Data & Kualitas Data"]
page = st.sidebar.radio("Navigasi", PAGES)

st.sidebar.markdown("---\n**Filter**")
dmin, dmax = DF_ALL["time"].min().date(), DF_ALL["time"].max().date()
dr = st.sidebar.date_input("Rentang tanggal", (dmin, dmax), min_value=dmin, max_value=dmax)
d0, d1 = (dr if isinstance(dr, tuple) and len(dr) == 2 else (dmin, dmax))
hr = st.sidebar.slider("Rentang jam", 0, 23, (0, 23))
source = st.sidebar.radio("Sumber data utama", ["SPKU", "LCS"], horizontal=True)
variant = st.sidebar.radio("Varian LCS", ["Valid", "Raw"], horizontal=True)
pol_opts = [c for c in D.POLLUTANTS if c in DF_ALL]
pols = st.sidebar.multiselect("Parameter polutan", pol_opts, default=pol_opts, format_func=label)

df = DF_ALL[(DF_ALL["time"].dt.date >= d0) & (DF_ALL["time"].dt.date <= d1) &
            DF_ALL["hour"].between(*hr)].copy()
if len(df) < 10:
    st.warning("Data hasil filter terlalu sedikit (< 10 jam). Perluas rentang filter.")
    st.stop()
st.sidebar.caption(f"{len(df)} jam terpilih dari {len(DF_ALL)} jam data.")

PM = pm_col(source, variant)
T, RH = env_cols(source, variant)
SRC_NAME = "SPKU" if source == "SPKU" else f"LCS {variant}"

st.markdown(f"""<div class="hero"><h1>AIR QUALITY MONITORING & ANALYTICS DASHBOARD</h1>
<p>Monitoring, Evaluasi, dan Analisis Kualitas Udara Berbasis Data SPKU dan Low-Cost Sensor (LCS)
· <span class="loc">Kelapa Gading, Jakarta</span> · {df['time'].min():%d %b %Y %H:%M} – {df['time'].max():%d %b %Y %H:%M}</p>
</div>""", unsafe_allow_html=True)
st.write("")


# ================================================================== analisis inti (dipakai lintas halaman)
def core_findings(d):
    f = {}
    pm = d["pm25_spku"].dropna()
    f["pm_mean"] = pm.mean()
    f["cat_mean"] = A.pm25_category(f["pm_mean"])[0]
    f["share"] = (d["pm25_spku"].dropna().apply(lambda v: A.pm25_category(v)[0])
                  .value_counts(normalize=True).reindex(A.CAT_ORDER).fillna(0) * 100)
    f["exceed_pct"] = (pm > 55.4).mean() * 100
    f["peak"] = A.peak_info(d, "pm25_spku")
    rate = A.high_hours(d)
    f["risk_hours"] = [int(h) for h in rate[rate >= 50].index]
    f["dominant"] = d["dominant"].value_counts(normalize=True) * 100
    f["ispu_mean"] = {p: d[p].apply(lambda v: A.ispu(v, p)).mean() for p in A.ISPU_BP if p in d}
    f["m_raw"] = A.agreement(d, "pm25_spku", "pm25_raw")
    f["m_valid"] = A.agreement(d, "pm25_spku", "pm25_valid")
    f["period_mean"] = d.groupby("period", observed=True)["pm25_spku"].mean()
    f["day_mean"] = d.groupby(["date", "day"])["pm25_spku"].mean()
    f["corr"] = A.pearson_table(d, "pm25_spku", ["temp_spku", "rh_spku", "rh_raw", "wind", "co", "no2", "so2", "o3"])
    return f


F = core_findings(df)


# ================================================================== HALAMAN 1
def page_overview():
    s = df[PM].dropna()
    last_row = df.dropna(subset=[PM]).iloc[-1]
    cat, color, advice = A.pm25_category(last_row[PM])
    c1, c2 = st.columns([1.15, 3])
    with c1:
        st.markdown(f"""<div class="status" style="background:{color}">
        <div style="font-size:.85rem;opacity:.9">Kondisi terkini · {SRC_NAME}</div>
        <div class="big">{fmt(last_row[PM])} <span style="font-size:1rem">µg/m³</span></div>
        <div style="font-size:1.15rem;font-weight:700">{cat}</div>
        <div style="font-size:.85rem;margin-top:.35rem">{loc(f"{last_row['time']:%A, %d %b %Y %H:%M}")} WIB</div>
        <div style="font-size:.85rem;margin-top:.5rem">{advice}</div></div>""", unsafe_allow_html=True)
    with c2:
        k = st.columns(3)
        kpi(k[0], f"Rata-rata PM2.5 ({SRC_NAME})", f"{fmt(s.mean())} µg/m³", chip(A.pm25_category(s.mean())[0]))
        kpi(k[1], "PM2.5 tertinggi", f"{fmt(s.max())} µg/m³", f"{df.loc[s.idxmax(), 'time']:%a %d/%m %H:%M}")
        kpi(k[2], "PM2.5 terendah", f"{fmt(s.min())} µg/m³", f"{df.loc[s.idxmin(), 'time']:%a %d/%m %H:%M}")
        st.write("")
        k = st.columns(3)
        kpi(k[0], f"Rata-rata suhu ({'SPKU' if source == 'SPKU' else 'LCS'})", f"{fmt(df[T].mean())} °C",
            f"rentang {fmt(df[T].min())}–{fmt(df[T].max())} °C")
        kpi(k[1], f"Rata-rata kelembapan ({'SPKU' if source == 'SPKU' else 'LCS'})", f"{fmt(df[RH].mean())} %",
            f"rentang {fmt(df[RH].min())}–{fmt(df[RH].max())} %")
        kpi(k[2], "Jumlah data pengukuran", f"{s.size} jam", f"dari {len(df)} jam terfilter")

    st.subheader("Perubahan PM2.5 terhadap waktu")
    show_all = st.checkbox("Tampilkan ketiga sumber PM2.5 sekaligus", value=False)
    fig = go.Figure()
    cols = [("pm25_spku", "SPKU"), ("pm25_valid", "LCS Valid"), ("pm25_raw", "LCS Raw")] if show_all \
        else [(PM, SRC_NAME)]
    for c, n in cols:
        fig.add_trace(go.Scatter(x=df["time"], y=df[c], name=n, mode="lines",
                                 line=dict(color=SERIES.get(n, NAVY), width=2)))
    pm_bands(fig, df[[c for c, _ in cols]].max().max())
    st.plotly_chart(style(fig, 400).update_yaxes(title="PM2.5 (µg/m³)"), width="stretch")
    share = s.apply(lambda v: A.pm25_category(v)[0]).value_counts(normalize=True).reindex(A.CAT_ORDER).fillna(0) * 100
    pk = A.peak_info(df, PM)
    insight(f"Selama periode terpilih, rata-rata PM2.5 ({SRC_NAME}) {fmt(s.mean())} µg/m³ berada pada kategori "
            f"<b>{A.pm25_category(s.mean())[0]}</b>. Sebanyak <b>{fmt(share['Tidak Sehat'] + share['Sangat Tidak Sehat'] + share['Berbahaya'])}%</b> "
            f"jam pengukuran melewati batas 55,4 µg/m³ (kategori Tidak Sehat ke atas). Puncak tertinggi terjadi pada "
            f"{pk['t_max']:%A %d %b pukul %H:%M} ({fmt(pk['max'])} µg/m³); secara rata-rata jam paling tercemar adalah "
            f"pukul {pk['peak_hour']:02d}:00 dan paling bersih pukul {pk['low_hour']:02d}:00.",
            "bad" if s.mean() > 55.4 else "warn" if s.mean() > 15.5 else "good")

    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("Suhu dan kelembapan")
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=df["time"], y=df[T], name=label(T), line=dict(color="#D7263D")), secondary_y=False)
        fig.add_trace(go.Scatter(x=df["time"], y=df[RH], name=label(RH), line=dict(color=BLUE)), secondary_y=True)
        fig.update_yaxes(title_text="Suhu (°C)", secondary_y=False)
        fig.update_yaxes(title_text="Kelembapan (%)", secondary_y=True)
        st.plotly_chart(style(fig, 340), width="stretch")
        r = df[[T, RH]].corr().iloc[0, 1]
        insight(f"Suhu dan kelembapan bergerak {'berlawanan' if r < 0 else 'searah'} (r = {r:.2f}): "
                + ("siang hari yang lebih panas diikuti udara yang lebih kering, pola harian khas daerah tropis."
                   if r < -.3 else "pola keduanya tidak menunjukkan siklus harian berlawanan yang tegas."))
    with c2:
        st.subheader("Proporsi kategori")
        fig = go.Figure(go.Bar(x=share.values, y=share.index, orientation="h",
                               marker_color=[A.CAT_COLORS[c] for c in share.index],
                               text=[f"{v:.0f}%" for v in share.values], textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, 340, legend=False).update_xaxes(title="% jam", range=[0, 110]),
                        width="stretch")
        st.caption("Kategori mengikuti titik batas ISPU PM2.5 (Permen LHK P.14/2020) yang diterapkan pada "
                   "data per jam sebagai pendekatan; ISPU resmi PM2.5 memakai rata-rata 24 jam.")


# ================================================================== HALAMAN 2
def page_pollutants():
    if not pols:
        st.info("Pilih minimal satu parameter polutan di sidebar.")
        return
    st.subheader("Ringkasan statistik polutan")
    summ = A.pollutant_summary(df, pols)
    summ["Waktu maks"] = summ["Waktu maks"].map(loc)
    st.dataframe(summ, width="stretch", hide_index=True)

    st.subheader("Tren konsentrasi")
    fig = make_subplots(rows=len(pols), cols=1, shared_xaxes=True, vertical_spacing=.03,
                        subplot_titles=[f"{label(p)} ({unit(p)})" for p in pols])
    for i, p in enumerate(pols, 1):
        fig.add_trace(go.Scatter(x=df["time"], y=df[p], name=label(p), line=dict(width=1.6,
                      color=px.colors.qualitative.Dark2[i % 8])), row=i, col=1)
        hi = df[p] > df[p].quantile(.9)
        fig.add_trace(go.Scatter(x=df.loc[hi, "time"], y=df.loc[hi, p], mode="markers", name="> P90",
                                 marker=dict(color="#D7263D", size=5), showlegend=(i == 1)), row=i, col=1)
    st.plotly_chart(style(fig, 170 * len(pols) + 60), width="stretch")
    st.caption("Titik merah = jam dengan konsentrasi di atas persentil ke-90 parameter tersebut (periode peningkatan).")

    st.subheader("Perbandingan berdasarkan jam pengukuran")
    c1, c2 = st.columns([1, 1])
    with c1:
        norm = st.toggle("Normalisasi (z-score) agar bisa dibandingkan antar satuan", value=True)
        prof = df.groupby("hour")[pols].mean()
        if norm:
            prof = (prof - prof.mean()) / prof.std()
        fig = go.Figure([go.Scatter(x=prof.index, y=prof[p], name=label(p), mode="lines+markers") for p in pols])
        fig.update_xaxes(title="Jam", dtick=2)
        fig.update_yaxes(title="z-score" if norm else "Konsentrasi")
        st.plotly_chart(style(fig, 380), width="stretch")
    with c2:
        pick = st.selectbox("Heatmap jam × tanggal untuk", pols, format_func=label)
        hm = df.pivot_table(index="date", columns="hour", values=pick, aggfunc="mean")
        fig = px.imshow(hm, aspect="auto", color_continuous_scale="YlOrRd",
                        labels=dict(x="Jam", y="Tanggal", color=unit(pick)))
        st.plotly_chart(style(fig, 380, legend=False), width="stretch")

    lines = []
    for p in pols:
        pk = A.peak_info(df, p)
        lines.append(f"<b>{label(p)}</b> memuncak rata-rata pukul {pk['peak_hour']:02d}:00 "
                     f"(maks {fmt(pk['max'])} {unit(p)} pada {pk['t_max']:%a %d/%m %H:%M})")
    insight("Waktu peningkatan konsentrasi: " + "; ".join(lines) + ".")

    st.subheader("Polutan yang paling perlu diperhatikan")
    ispu_pols = [p for p in pols if p in A.ISPU_BP]
    if ispu_pols:
        c1, c2 = st.columns(2)
        im = pd.Series({p: df[f"ispu_{p}"].mean() for p in ispu_pols}).sort_values()
        fig = go.Figure(go.Bar(x=im.values, y=[label(p) for p in im.index], orientation="h",
                               marker_color=[A.ispu_category(v)[1] for v in im.values],
                               text=[f"{v:.0f}" for v in im.values], textposition="outside"))
        fig.add_vline(x=100, line_dash="dash", line_color="#F28C28", annotation_text="batas Sedang/Tidak Sehat")
        c1.plotly_chart(style(fig, 300, legend=False).update_layout(title="Rata-rata sub-indeks ISPU"),
                        width="stretch")
        dom = df["dominant"].value_counts(normalize=True) * 100
        fig = go.Figure(go.Pie(labels=[label(p) for p in dom.index], values=dom.values, hole=.55,
                               marker_colors=px.colors.qualitative.Dark2))
        c2.plotly_chart(style(fig, 300).update_layout(title="Polutan penentu ISPU (% jam)"), width="stretch")
        top = im.index[-1]
        insight(f"Karena satuan tiap polutan berbeda, perbandingan dilakukan dengan sub-indeks ISPU. "
                f"<b>{pname(top)}</b> memiliki sub-indeks rata-rata tertinggi ({im.iloc[-1]:.0f}, kategori "
                f"{A.ispu_category(im.iloc[-1])[0]}) dan menjadi polutan penentu pada {dom.get(top, 0):.0f}% jam. "
                + " ".join(f"{label(p)} rata-rata ISPU {im[p]:.0f} ({A.ispu_category(im[p])[0]})." for p in im.index[:-1])
                + " Artinya prioritas pengendalian dan komunikasi risiko sebaiknya difokuskan pada "
                + f"{pname(top)}.", "bad" if im.iloc[-1] > 100 else "warn")
    if "co2" in pols:
        st.caption("CO2 berasal dari LCS (raw) dan tidak memiliki baku mutu ISPU; dipakai sebagai indikator "
                   "aktivitas pembakaran/ventilasi, bukan polutan kriteria.")


# ================================================================== HALAMAN 3
PAIRS = {"PM2.5: SPKU vs LCS Raw": ("pm25_spku", "pm25_raw"),
         "PM2.5: SPKU vs LCS Valid": ("pm25_spku", "pm25_valid"),
         "Suhu: SPKU vs LCS": ("temp_spku", "temp_lcs"),
         "Kelembapan: SPKU vs LCS": ("rh_spku", "rh_raw")}


def page_compare():
    rows = []
    for name, (a, b) in PAIRS.items():
        m = A.agreement(df, a, b)
        if m:
            rows.append({"Perbandingan": name, "n": m["n"], "MAE": m["MAE"], "RMSE": m["RMSE"],
                         "MAPE (%)": m["MAPE"], "Bias (LCS−SPKU)": m["Bias"], "Pearson r": m["r"],
                         "R²": m["R2"], "Slope": m["slope"], "Intercept": m["intercept"]})
    met = pd.DataFrame(rows)
    st.subheader("Metrik kesesuaian LCS terhadap SPKU")
    st.dataframe(met.style.format(precision=3), width="stretch", hide_index=True)

    fig = go.Figure(go.Bar(x=met["Perbandingan"], y=met["Pearson r"], marker_color=BLUE,
                           text=met["Pearson r"].round(2), textposition="outside"))
    fig.add_hline(y=.7, line_dash="dash", line_color="#2E9E5B", annotation_text="r = 0,7 (kuat)")
    st.plotly_chart(style(fig, 300, legend=False).update_yaxes(range=[min(0, met["Pearson r"].min() - .1), 1.1],
                    title="Pearson r"), width="stretch")

    sel = st.selectbox("Pilih pasangan untuk dianalisis", list(PAIRS))
    a, b = PAIRS[sel]
    m = A.agreement(df, a, b)
    c1, c2 = st.columns([1.6, 1])
    with c1:
        fig = go.Figure([go.Scatter(x=df["time"], y=df[a], name="SPKU", line=dict(color=NAVY)),
                         go.Scatter(x=df["time"], y=df[b], name=label(b), line=dict(color="#E07A2E"))])
        st.plotly_chart(style(fig, 360).update_yaxes(title=unit(a)).update_layout(title="Time series"),
                        width="stretch")
    with c2:
        d = df[[a, b, "time"]].dropna()
        lo, hi = d[[a, b]].min().min(), d[[a, b]].max().max()
        fig = go.Figure([go.Scatter(x=d[a], y=d[b], mode="markers", name="Data",
                                    marker=dict(color=BLUE, size=6, opacity=.6), customdata=d["time"],
                                    hovertemplate="SPKU %{x:.1f}<br>LCS %{y:.1f}<br>%{customdata|%d/%m %H:%M}"),
                         go.Scatter(x=[lo, hi], y=[lo, hi], name="1:1", line=dict(dash="dash", color=GREY)),
                         go.Scatter(x=[lo, hi], y=[m["intercept"] + m["slope"] * lo, m["intercept"] + m["slope"] * hi],
                                    name=f"Regresi (y={m['slope']:.2f}x{m['intercept']:+.1f})", line=dict(color="#D7263D"))])
        fig.update_layout(hovermode="closest", title="Scatter SPKU vs LCS")
        st.plotly_chart(style(fig, 360).update_xaxes(title=f"SPKU ({unit(a)})").update_yaxes(title=f"LCS ({unit(b)})"),
                        width="stretch")
    err = (df[b] - df[a])
    c1, c2 = st.columns(2)
    fig = go.Figure(go.Scatter(x=df["time"], y=err, mode="lines", line=dict(color=GREY)))
    fig.add_hline(y=0, line_color=NAVY)
    c1.plotly_chart(style(fig, 260, legend=False).update_layout(title="Selisih LCS − SPKU terhadap waktu"),
                    width="stretch")
    eh = df.assign(err=err).groupby("hour")["err"].mean()
    fig = go.Figure(go.Bar(x=eh.index, y=eh.values, marker_color=np.where(eh.values > 0, "#E07A2E", BLUE)))
    c2.plotly_chart(style(fig, 260, legend=False).update_layout(title="Rata-rata selisih per jam").update_xaxes(dtick=2),
                    width="stretch")
    var_name = sel.split(":")[0]
    txt = A.agreement_verdict(m, var_name)
    if a == "rh_spku":
        txt += (" Catatan: kelembapan SPKU tercatat jauh lebih rendah dan berfluktuasi tajam dibanding LCS; "
                "selisih sebesar ini lebih mungkin menandakan masalah sensor/pencatatan di salah satu alat "
                "daripada perbedaan kondisi udara, sehingga perlu diverifikasi sebelum dipakai untuk koreksi.")
    if a == "temp_spku":
        txt += (" Selisih suhu yang membesar pada siang hari umum terjadi pada LCS akibat pemanasan rumah sensor "
                "oleh radiasi matahari.") if eh.loc[10:15].mean() > eh.mean() else ""
    insight(txt, "good" if m["r"] >= .7 and (np.isnan(m["MAPE"]) or m["MAPE"] < 20) else "warn")

    # Bonus: kalibrasi
    st.subheader("Simulasi kalibrasi LCS (regresi linier)")
    cal = A.calibrate(DF_ALL)
    if cal:
        b4, af = cal["before"], cal["after"]
        k = st.columns(4)
        kpi(k[0], "MAE sebelum (uji)", fmt(b4["MAE"], 2), "LCS Raw vs SPKU")
        kpi(k[1], "MAE sesudah (uji)", fmt(af["MAE"], 2), "LCS terkalibrasi vs SPKU")
        kpi(k[2], "RMSE sebelum → sesudah", f"{fmt(b4['RMSE'], 1)} → {fmt(af['RMSE'], 1)}", "µg/m³")
        kpi(k[3], "Bias sebelum → sesudah", f"{fmt(b4['Bias'], 1)} → {fmt(af['Bias'], 1)}", "µg/m³")
        t = cal["full"]
        fig = go.Figure([go.Scatter(x=t["time"], y=t["pm25_spku"], name="SPKU", line=dict(color=NAVY)),
                         go.Scatter(x=t["time"], y=t["pm25_raw"], name="LCS Raw", line=dict(color="#E07A2E", width=1)),
                         go.Scatter(x=t["time"], y=t["pm25_cal"], name="LCS terkalibrasi", line=dict(color="#2E9E5B"))])
        fig.add_vline(x=cal["test"]["time"].iloc[0], line_dash="dot", annotation_text="mulai data uji")
        st.plotly_chart(style(fig, 330), width="stretch")
        insight(f"Model {cal['eq']} dilatih pada 70% data awal (urut waktu) dan diuji pada 30% sisanya. "
                f"Pada data uji, MAE turun dari {fmt(b4['MAE'], 2)} menjadi {fmt(af['MAE'], 2)} µg/m³ "
                f"({(1 - af['MAE'] / b4['MAE']) * 100:.0f}%). Ini menunjukkan sebagian besar penyimpangan LCS "
                "bersifat sistematis dan dapat dikoreksi; namun model ini hanya dari ±1 minggu data sehingga perlu "
                "divalidasi ulang dengan periode lebih panjang sebelum dipakai operasional.",
                "good" if af["MAE"] < b4["MAE"] else "warn")


# ================================================================== HALAMAN 4
ENV = ["pm25_spku", "temp_spku", "rh_spku", "temp_lcs", "rh_raw", "wind", "co", "no2", "so2", "o3", "co2"]


def trend_fig(x, y, xl, yl, color_by=None):
    d = df[[x, y, "period"]].dropna()
    fig = px.scatter(d, x=x, y=y, color="period" if color_by else None, opacity=.7,
                     color_discrete_sequence=["#14213D", "#3A8DDE", "#E9C23A", "#E07A2E"])
    k, c = np.polyfit(d[x], d[y], 1)
    xs = np.linspace(d[x].min(), d[x].max(), 20)
    fig.add_trace(go.Scatter(x=xs, y=k * xs + c, name="Tren linier", line=dict(color="#D7263D", width=2.5)))
    fig.update_layout(hovermode="closest")
    return style(fig, 340).update_xaxes(title=xl).update_yaxes(title=yl), k


def page_environment():
    cols = [c for c in ENV if c in df]
    st.subheader("Heatmap korelasi Pearson antarparameter")
    cm = df[cols].corr()
    fig = px.imshow(cm.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    x=[label(c) for c in cols], y=[label(c) for c in cols])
    st.plotly_chart(style(fig, 560, legend=False), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig, k = trend_fig("temp_spku", "pm25_spku", "Suhu SPKU (°C)", "PM2.5 SPKU (µg/m³)", True)
        st.plotly_chart(fig.update_layout(title="Suhu vs PM2.5"), width="stretch")
        r = cm.loc["temp_spku", "pm25_spku"]
        insight(f"Korelasi suhu–PM2.5 {A.r_strength(r)} (r = {r:.2f}); setiap kenaikan 1 °C diikuti perubahan "
                f"PM2.5 rata-rata {k:+.1f} µg/m³. " + ("Pola negatif konsisten dengan lapisan pencampuran atmosfer yang "
                "lebih tinggi saat siang hangat sehingga partikel lebih terencerkan, dan lebih rendah saat malam "
                "sehingga partikel terperangkap dekat permukaan." if r < -.2 else
                "Hubungan suhu dengan PM2.5 tidak dominan pada periode ini."))
    with c2:
        rh_choice = st.radio("Kelembapan dari", ["LCS", "SPKU"], horizontal=True)
        rhc = "rh_raw" if rh_choice == "LCS" else "rh_spku"
        fig, k = trend_fig(rhc, "pm25_spku", f"{label(rhc)} (%)", "PM2.5 SPKU (µg/m³)", True)
        st.plotly_chart(fig.update_layout(title="Kelembapan vs PM2.5"), width="stretch")
        r = cm.loc[rhc, "pm25_spku"]
        insight(f"Korelasi kelembapan–PM2.5 {A.r_strength(r)} (r = {r:.2f}). " + (
            "Kelembapan tinggi umumnya terjadi malam–pagi saat udara stabil, sehingga keduanya naik bersamaan; "
            "selain itu partikel higroskopis dapat menyerap uap air dan membesar." if r > .2 else
            "Tidak tampak hubungan positif yang jelas antara kelembapan dan PM2.5 pada data ini."))

    st.subheader("Hubungan gas pencemar dan angin dengan PM2.5")
    xsel = st.selectbox("Variabel sumbu-x", [c for c in ["co", "no2", "so2", "o3", "wind", "co2"] if c in df],
                        format_func=label)
    c1, c2 = st.columns([1.3, 1])
    fig, k = trend_fig(xsel, "pm25_spku", f"{label(xsel)} ({unit(xsel)})", "PM2.5 SPKU (µg/m³)", True)
    c1.plotly_chart(fig, width="stretch")
    ct = F["corr"].copy()
    fig = go.Figure(go.Bar(y=ct["Variabel"], x=ct["r Pearson"], orientation="h",
                           marker_color=np.where(ct["r Pearson"] > 0, "#E07A2E", BLUE),
                           text=ct["r Pearson"], textposition="outside"))
    fig.update_yaxes(autorange="reversed")
    c2.plotly_chart(style(fig, 340, legend=False).update_layout(title="Korelasi tiap parameter dengan PM2.5")
                    .update_xaxes(range=[-1, 1]), width="stretch")
    g = F["corr"].set_index("Variabel")
    notes = []
    for c, mech in [("co", "CO dan PM2.5 sama-sama hasil pembakaran (kendaraan, pembakaran terbuka) sehingga wajar naik bersama"),
                    ("no2", "NO2 terutama dari emisi kendaraan; korelasi positif mengindikasikan sumber lalu lintas yang sama"),
                    ("o3", "O3 adalah polutan sekunder yang terbentuk saat siang terik, ketika PM2.5 justru terencerkan; korelasi negatif umum terjadi"),
                    ("wind", "angin yang lebih kencang mendispersikan partikel sehingga cenderung menurunkan PM2.5"),
                    ("so2", "SO2 terkait pembakaran bahan bakar bersulfur (industri/diesel)")]:
        if label(c) in g.index:
            r = g.loc[label(c), "r Pearson"]
            notes.append(f"<b>{label(c)}</b> r = {r:.2f} ({g.loc[label(c), 'Kekuatan']}) — {mech}.")
    insight("<br>".join(notes))

    st.subheader("Pola harian parameter lingkungan (z-score)")
    pc = [c for c in ["pm25_spku", "temp_spku", "rh_raw", "wind", "co", "o3"] if c in df]
    prof = df.groupby("hour")[pc].mean()
    prof = (prof - prof.mean()) / prof.std()
    fig = go.Figure([go.Scatter(x=prof.index, y=prof[c], name=label(c), mode="lines",
                                line=dict(width=3.5 if c == "pm25_spku" else 1.8)) for c in pc])
    st.plotly_chart(style(fig, 360).update_xaxes(title="Jam", dtick=2), width="stretch")
    insight("<b>Korelasi bukan sebab-akibat.</b> Nilai r hanya menunjukkan dua parameter berubah bersamaan. "
            "Suhu, kelembapan, angin, dan PM2.5 sama-sama dikendalikan siklus harian (radiasi matahari, tinggi lapisan "
            "pencampuran, pola lalu lintas), sehingga korelasi di atas dapat muncul karena faktor ketiga tersebut. "
            "Membuktikan hubungan kausal memerlukan data lebih panjang, informasi sumber emisi, dan pemodelan "
            "yang mengontrol variabel pengganggu.", "warn")


# ================================================================== HALAMAN 5
def h0h1(h0, h1):
    st.markdown(f"- **H0:** {h0}\n- **H1:** {h1}")


def page_stats():
    st.caption(f"Taraf signifikansi α = 0,05 · data mengikuti filter sidebar ({len(df)} jam).")
    tabs = st.tabs(["1. Normalitas", "2. Korelasi Pearson", "3. Paired t-test", "4. ANOVA", "5. Chi-Square"])

    with tabs[0]:
        st.markdown("**Tujuan:** memeriksa apakah data berdistribusi normal sebagai dasar memilih uji parametrik "
                    "atau nonparametrik. **Metode:** Shapiro–Wilk.")
        h0h1("data berdistribusi normal", "data tidak berdistribusi normal")
        cols = ["pm25_spku", "pm25_valid", "pm25_raw", "temp_spku", "rh_raw", "co", "no2", "so2", "o3"]
        nt = A.normality(df, [c for c in cols if c in df])
        st.dataframe(nt.assign(**{"p-value": nt["p-value"].map(A.p_fmt)}), width="stretch", hide_index=True)
        pick = st.selectbox("Lihat distribusi", [c for c in cols if c in df], format_func=label)
        s = df[pick].dropna()
        c1, c2 = st.columns(2)
        c1.plotly_chart(style(px.histogram(s, nbins=25, color_discrete_sequence=[BLUE]), 300, False)
                        .update_layout(title="Histogram"), width="stretch")
        (osm, osr), (sl, ic, _) = stats.probplot(s)
        fig = go.Figure([go.Scatter(x=osm, y=osr, mode="markers", marker_color=BLUE),
                         go.Scatter(x=osm, y=sl * osm + ic, line_color="#D7263D")])
        c2.plotly_chart(style(fig, 300, False).update_layout(title="Q-Q plot"), width="stretch")
        nn = nt[nt["Keputusan"].str.startswith("Tolak")]["Variabel"].tolist()
        insight(f"{len(nn)} dari {len(nt)} variabel tidak normal ({', '.join(nn) if nn else '-'}). "
                "Untuk variabel tersebut, hasil uji parametrik didampingi padanan nonparametrik "
                "(Spearman, Wilcoxon, Kruskal–Wallis). Dengan n > 100, uji t dan ANOVA relatif tahan terhadap "
                "pelanggaran normalitas ringan (teorema limit pusat), tetapi pembanding nonparametrik tetap disajikan.")

    with tabs[1]:
        st.markdown("**Tujuan:** mengukur kekuatan dan arah hubungan linier antara PM2.5 SPKU dan parameter lain.")
        h0h1("tidak ada hubungan linier (ρ = 0)", "terdapat hubungan linier (ρ ≠ 0)")
        ct = F["corr"]
        st.dataframe(ct.assign(**{"p-value": ct["p-value"].map(A.p_fmt)}), width="stretch", hide_index=True)
        sig = ct[ct["Signifikan"] == "Ya"]
        insight("Hubungan signifikan dengan PM2.5: " + ("; ".join(
            f"{r['Variabel']} ({r['Kekuatan']}, r = {r['r Pearson']:.2f})" for _, r in sig.iterrows()) if len(sig) else "tidak ada")
            + ". Kolom ρ Spearman disertakan karena sebagian variabel tidak normal; bila r dan ρ searah dan "
            "besarnya mirip, kesimpulan korelasi dapat dianggap stabil.")

    with tabs[2]:
        st.markdown("**Tujuan:** menguji apakah rata-rata PM2.5 yang diukur LCS berbeda dari SPKU pada jam yang sama. "
                    "Karena kedua alat mengukur pada waktu yang sama, data **berpasangan** → paired t-test "
                    "(pembanding nonparametrik: Wilcoxon signed-rank).")
        h0h1("rata-rata selisih LCS − SPKU = 0", "rata-rata selisih LCS − SPKU ≠ 0")
        rows = []
        for nm, b in [("LCS Raw", "pm25_raw"), ("LCS Valid", "pm25_valid")]:
            r = A.paired_test(df, "pm25_spku", b)
            rows.append({"Pasangan": f"SPKU vs {nm}", "n": r["n"], "Rata-rata selisih": round(r["mean_diff"], 2),
                         "t": round(r["t"], 3), "p (t-test)": A.p_fmt(r["p"]), "Wilcoxon W": round(r["W"], 1),
                         "p (Wilcoxon)": A.p_fmt(r["p_w"]), "Normalitas selisih (p)": A.p_fmt(r["shapiro_p"]),
                         "Cohen dz": round(r["cohen_dz"], 2), "Keputusan": A.decision(r["p"])})
            rows[-1]["_r"] = r
        st.dataframe(pd.DataFrame(rows).drop(columns="_r"), width="stretch", hide_index=True)
        txt = []
        for row in rows:
            r = row["_r"]
            eff = "kecil" if abs(r["cohen_dz"]) < .5 else "sedang" if abs(r["cohen_dz"]) < .8 else "besar"
            txt.append(f"<b>{row['Pasangan']}</b>: {A.decision(r['p'])}. LCS rata-rata "
                       f"{'lebih tinggi' if r['mean_diff'] > 0 else 'lebih rendah'} {abs(r['mean_diff']):.1f} µg/m³ "
                       f"dengan ukuran efek {eff} (dz = {r['cohen_dz']:.2f})"
                       + (" — perbedaan nyata secara statistik dan praktis." if r["p"] < .05 and eff != "kecil"
                          else " — signifikan secara statistik tetapi kecil secara praktis." if r["p"] < .05 else "."))
        insight("<br>".join(txt) + "<br>Penurunan selisih dari Raw ke Valid menunjukkan seberapa efektif "
                "koreksi/validasi bawaan LCS.")

    with tabs[3]:
        st.markdown("**Tujuan:** menguji apakah rata-rata PM2.5 SPKU berbeda antar kelompok waktu.")
        grp = st.radio("Kelompok", ["Periode hari (4 kelompok)", "Hari (hanya hari dengan ≥ 20 jam data)"], horizontal=True)
        if grp.startswith("Periode"):
            gcol, d = "period", df
        else:
            cnt = df.groupby("day")["pm25_spku"].count()
            full = cnt[cnt >= 20].index
            d = df[df["day"].isin(full)]
            gcol = "day"
            if len(cnt) > len(full):
                st.caption(f"Dikeluarkan karena data parsial: {', '.join(cnt[cnt < 20].index)}.")
        h0h1("rata-rata PM2.5 semua kelompok sama", "minimal satu kelompok memiliki rata-rata berbeda")
        res = A.anova_groups(d, "pm25_spku", gcol)
        if res is None:
            st.info("Kelompok yang layak dibandingkan kurang dari dua pada filter ini.")
        else:
            st.dataframe(res["summary"], width="stretch", hide_index=True)
            k = st.columns(4)
            kpi(k[0], "F (ANOVA satu arah)", fmt(res["F"], 3), f"p = {A.p_fmt(res['p'])}")
            kpi(k[1], "Kruskal–Wallis H", fmt(res["H"], 3), f"p = {A.p_fmt(res['p_kw'])}")
            kpi(k[2], "Levene (homogenitas)", f"p = {A.p_fmt(res['levene_p'])}",
                "varians homogen" if res["levene_p"] >= .05 else "varians tidak homogen")
            kpi(k[3], "Eta squared (η²)", fmt(res["eta2"], 3), "proporsi variasi dijelaskan kelompok")
            fig = px.box(d, x=gcol, y="pm25_spku", color_discrete_sequence=[BLUE], points="outliers")
            st.plotly_chart(style(fig, 330, False).update_yaxes(title="PM2.5 SPKU (µg/m³)").update_xaxes(title=""),
                            width="stretch")
            if res["tukey"] is not None:
                st.markdown("**Uji lanjut Tukey HSD**")
                st.dataframe(res["tukey"].assign(**{"p-value": res["tukey"]["p-value"].map(A.p_fmt)}),
                             width="stretch", hide_index=True)
            hi_g = res["summary"].sort_values("Rata-rata").iloc[-1]
            lo_g = res["summary"].sort_values("Rata-rata").iloc[0]
            caveat = "" if res["normal"] and res["levene_p"] >= .05 else (
                " Asumsi normalitas/homogenitas tidak sepenuhnya terpenuhi, sehingga keputusan dikonfirmasi dengan "
                f"Kruskal–Wallis ({A.decision(res['p_kw'])}).")
            insight(f"{A.decision(res['p'])} (p = {A.p_fmt(res['p'])}). Rata-rata tertinggi pada <b>{hi_g['Kelompok']}</b> "
                    f"({hi_g['Rata-rata']} µg/m³) dan terendah pada <b>{lo_g['Kelompok']}</b> ({lo_g['Rata-rata']} µg/m³). "
                    f"Kelompok waktu menjelaskan {res['eta2'] * 100:.0f}% variasi PM2.5.{caveat}")

    with tabs[4]:
        st.markdown("**Tujuan (a):** menguji apakah kategori PM2.5 (≤ 55,4 vs > 55,4 µg/m³) berhubungan dengan periode hari.")
        h0h1("kategori PM2.5 independen terhadap periode hari", "kategori PM2.5 bergantung pada periode hari")
        d = df.dropna(subset=["pm25_spku"]).assign(
            kat=lambda x: np.where(x["pm25_spku"] > 55.4, "Tidak Sehat+ (>55,4)", "Baik/Sedang (≤55,4)"))
        res = A.chi_square(d, "period", "kat")
        if res:
            c1, c2 = st.columns(2)
            c1.markdown("Frekuensi teramati"); c1.dataframe(res["table"], width="stretch")
            c2.markdown("Frekuensi harapan"); c2.dataframe(res["expected"].round(1), width="stretch")
            k = st.columns(4)
            kpi(k[0], "χ²", fmt(res["chi2"], 3), f"df = {res['dof']}")
            kpi(k[1], "p-value", A.p_fmt(res["p"]), A.decision(res["p"]))
            kpi(k[2], "Cramér's V", fmt(res["cramer_v"], 3), "kekuatan asosiasi")
            kpi(k[3], "Sel harapan < 5", f"{res['low_pct']:.0f}%", "syarat ≤ 20%: " + ("terpenuhi" if res["valid"] else "tidak terpenuhi"))
            if res["valid"]:
                share = (res["table"].iloc[:, 1] / res["table"].sum(axis=1) * 100).round(0)
                insight(f"{A.decision(res['p'])}: " + ("kejadian PM2.5 tinggi <b>bergantung</b> pada waktu. "
                        if res["p"] < .05 else "tidak cukup bukti bahwa kejadian PM2.5 tinggi bergantung pada waktu. ")
                        + "Persentase jam > 55,4 µg/m³: " + ", ".join(f"{i} {v:.0f}%" for i, v in share.items()) + ".")
            else:
                insight("Syarat frekuensi harapan tidak terpenuhi, sehingga hasil Chi-Square tidak dijadikan dasar "
                        "keputusan. Perluas rentang data/filter agar setiap sel memiliki frekuensi harapan ≥ 5.", "warn")
        st.markdown("---\n**Tujuan (b):** menguji kesepakatan klasifikasi LCS dengan SPKU (data berpasangan → "
                    "McNemar eksak + Cohen's kappa, bukan Chi-Square independensi).")
        h0h1("proporsi jam 'Tidak Sehat+' menurut LCS sama dengan SPKU",
             "proporsi jam 'Tidak Sehat+' menurut LCS berbeda dengan SPKU")
        rows = []
        for nm, b in [("LCS Raw", "pm25_raw"), ("LCS Valid", "pm25_valid")]:
            dd = df[["pm25_spku", b]].dropna().gt(55.4).astype(int)
            r = A.mcnemar(dd, "pm25_spku", b)
            rows.append({"Pasangan": f"SPKU vs {nm}", "Kesepakatan (%)": round(r["agree"], 1),
                         "LCS tinggi, SPKU tidak": r["b"], "SPKU tinggi, LCS tidak": r["c"],
                         "p McNemar": A.p_fmt(r["p"]), "Cohen κ": round(r["kappa"], 2), "Keputusan": A.decision(r["p"])})
        mt = pd.DataFrame(rows)
        st.dataframe(mt, width="stretch", hide_index=True)
        insight(" ".join(f"<b>{r['Pasangan']}</b>: klasifikasi sama pada {r['Kesepakatan (%)']}% jam (κ = {r['Cohen κ']}); "
                         f"LCS memberi {r['LCS tinggi, SPKU tidak']} 'alarm palsu' dan melewatkan {r['SPKU tinggi, LCS tidak']} jam tinggi."
                         for r in rows))


# ================================================================== HALAMAN 6
def recommendations(f):
    rec = []
    pk = f["peak"]
    if f["exceed_pct"] > 10:
        rec.append(("Atur aktivitas luar ruangan pada jam rawan",
                    f"PM2.5 melewati 55,4 µg/m³ pada {f['exceed_pct']:.0f}% jam. "
                    + (f"Jam yang ≥ 50% kejadiannya tinggi: {A.contiguous_windows(f['risk_hours'])} WIB. "
                       if f["risk_hours"] else f"Jam rata-rata tertinggi: {pk['peak_hour']:02d}:00 WIB. ")
                    + f"Periode dengan rata-rata terendah adalah {f['period_mean'].idxmin()} ({f['period_mean'].min():.1f} µg/m³), "
                    "sehingga sekolah, fasilitas olahraga, dan kelompok sensitif disarankan menjadwalkan aktivitas luar "
                    "ruangan pada periode tersebut dan memakai masker (KN95) bila harus beraktivitas di jam rawan.", "bad"))
    worst_day = f["day_mean"].idxmax()
    rec.append(("Perhatian khusus pada hari dengan konsentrasi tertinggi",
                f"Rata-rata harian tertinggi pada {worst_day[1]}, {worst_day[0]:%d %b} ({f['day_mean'].max():.1f} µg/m³). "
                "Pengelola lingkungan dapat menelusuri aktivitas pada hari tersebut (lalu lintas, pembakaran, cuaca) "
                "untuk mengidentifikasi sumber.", "warn"))
    if f["ispu_mean"]:
        top = max(f["ispu_mean"], key=f["ispu_mean"].get)
        rec.append((f"Prioritaskan pengendalian {pname(top)}",
                    f"{pname(top)} memiliki sub-indeks ISPU rata-rata {f['ispu_mean'][top]:.0f}, jauh di atas polutan lain. "
                    "Upaya pengendalian (uji emisi kendaraan, pengawasan pembakaran terbuka, penghijauan penyaring partikel) "
                    "dan informasi publik sebaiknya berfokus pada parameter ini.", "bad" if f["ispu_mean"][top] > 100 else "warn"))
    co = f["corr"].set_index("Variabel")
    if "CO" in co.index and co.loc["CO", "r Pearson"] > .4:
        rec.append(("Indikasi sumber pembakaran/lalu lintas",
                    f"PM2.5 berkorelasi {co.loc['CO', 'Kekuatan']} dengan CO (r = {co.loc['CO', 'r Pearson']:.2f}). "
                    "Pemantauan tambahan di dekat ruas jalan padat dan pada jam sibuk dapat mengonfirmasi kontribusi lalu lintas.", "warn"))
    m = f["m_valid"] or f["m_raw"]
    if m and (m["MAPE"] > 15 or abs(m["Bias"]) > 5):
        rec.append(("Kalibrasi dan pemeriksaan LCS",
                    f"LCS Valid masih menyimpang dari SPKU (bias {m['Bias']:+.1f} µg/m³, MAPE {m['MAPE']:.0f}%). "
                    "Lakukan kolokasi berkala dengan SPKU, terapkan faktor koreksi berbasis regresi (lihat halaman "
                    "Perbandingan), dan periksa sensor kelembapan karena RH memengaruhi pembacaan partikel optik.", "warn"))
    rec.append(("Pemantauan lanjutan",
                f"Data mencakup {len(df)} jam (±{len(df) / 24:.0f} hari). Pola jam dan hari perlu dikonfirmasi dengan "
                "data beberapa minggu/musim agar dapat dibedakan antara pola rutin dan kejadian sesaat.", ""))
    return rec


def page_info():
    f = F
    pk = f["peak"]
    cat = f["cat_mean"]
    st.subheader("Jawaban atas pertanyaan utama")
    qa = []
    unhealthy = f["share"][["Tidak Sehat", "Sangat Tidak Sehat", "Berbahaya"]].sum()
    qa.append(("Bagaimana kondisi kualitas udara di lokasi pengukuran?",
               f"Rata-rata PM2.5 SPKU {f['pm_mean']:.1f} µg/m³ ({chip(cat)}). Kategori Baik {f['share']['Baik']:.0f}%, "
               f"Sedang {f['share']['Sedang']:.0f}%, dan Tidak Sehat ke atas {unhealthy:.0f}% dari jam pengukuran. "
               + ("Kualitas udara cenderung buruk dan berisiko bagi kelompok sensitif." if unhealthy > 30 else
                  "Kualitas udara umumnya sedang dengan episode tidak sehat yang berulang." if unhealthy > 10 else
                  "Kualitas udara umumnya baik–sedang.")))
    top = max(f["ispu_mean"], key=f["ispu_mean"].get)
    dom = f["dominant"]
    qa.append(("Polutan apa yang paling perlu diperhatikan?",
               f"<b>{pname(top)}</b> — sub-indeks ISPU rata-rata {f['ispu_mean'][top]:.0f} dan menjadi polutan penentu "
               f"pada {dom.get(top, 0):.0f}% jam. Kategori rata-rata polutan lain: "
               + ", ".join(f"{pname(p)} {A.ispu_category(v)[0]} (ISPU {v:.0f})" for p, v in f["ispu_mean"].items() if p != top) + "."))
    worst_p = f["period_mean"].idxmax()
    worst_day = f["day_mean"].idxmax()
    qa.append(("Kapan kualitas udara mengalami kondisi terburuk?",
               f"Nilai tertinggi {pk['max']:.1f} µg/m³ pada {pk['t_max']:%A %d %b %H:%M} WIB. Secara pola, periode "
               f"<b>{worst_p}</b> memiliki rata-rata tertinggi ({f['period_mean'].max():.1f} µg/m³), jam puncak rata-rata "
               f"pukul {pk['peak_hour']:02d}:00, dan hari terburuk {worst_day[1]} {worst_day[0]:%d %b} "
               f"({f['day_mean'].max():.1f} µg/m³). "
               + (f"Jam rawan (≥ 50% kejadian > 55,4 µg/m³): {A.contiguous_windows(f['risk_hours'])}." if f["risk_hours"] else "")))
    co = f["corr"].set_index("Variabel")
    gt = lambda n: co.loc[n, "r Pearson"] if n in co.index else np.nan
    rt, rr, rw = gt("Suhu SPKU"), gt("Kelembapan LCS Raw"), gt("Kecepatan angin")
    meteo_weak = max(abs(rt), abs(rr)) < .3
    strongest = co.index[0]
    qa.append(("Bagaimana hubungan suhu dan kelembapan dengan perubahan polutan?",
               f"Suhu–PM2.5 r = {rt:.2f} ({A.r_strength(rt)}); kelembapan LCS–PM2.5 r = {rr:.2f} "
               f"({A.r_strength(rr)}); angin–PM2.5 r = {rw:.2f} ({A.r_strength(rw)}). "
               + ("Pada periode ini suhu dan kelembapan <b>tidak</b> menjelaskan banyak variasi PM2.5; perubahan PM2.5 "
                  f"lebih erat mengikuti <b>{strongest}</b> (r = {co.loc[strongest, 'r Pearson']:.2f}), yang mengarah "
                  "pada pengaruh sumber emisi (aktivitas pembakaran/lalu lintas) dibanding kondisi meteorologi. "
                  if meteo_weak else
                  "Kondisi meteorologi ikut berperan: udara yang lebih dingin/lembap dan tenang cenderung memerangkap "
                  "partikel, sedangkan udara panas dan berangin mengencerkannya. ")
               + "Ini adalah asosiasi statistik, bukan bukti sebab-akibat."))
    mr, mv = f["m_raw"], f["m_valid"]
    usable = mv and mv["r"] >= .7
    qa.append(("Seberapa baik hasil pengukuran LCS dibandingkan SPKU?",
               f"LCS Raw: r = {mr['r']:.2f}, MAE {mr['MAE']:.1f}, MAPE {mr['MAPE']:.0f}%. "
               f"LCS Valid: r = {mv['r']:.2f}, MAE {mv['MAE']:.1f}, MAPE {mv['MAPE']:.0f}%. "
               + ("LCS <b>layak untuk memantau perubahan/tren</b> kualitas udara (naik-turunnya selaras dengan SPKU), "
                  "tetapi nilai absolutnya masih perlu koreksi sebelum dipakai untuk menentukan kategori resmi."
                  if usable else "LCS belum cukup andal mengikuti perubahan SPKU dan perlu kalibrasi ulang.")))
    qa.append(("Informasi apa yang dapat digunakan untuk mengambil tindakan?",
               "Lihat rekomendasi berbasis data di bawah: jam rawan untuk aktivitas luar ruangan, polutan prioritas, "
               "indikasi sumber, dan kebutuhan kalibrasi LCS."))
    for q, a in qa:
        with st.expander(q, expanded=True):
            insight(a)

    st.subheader("Pola kualitas udara berdasarkan jam dan hari")
    c1, c2 = st.columns([1.4, 1])
    hm = df.pivot_table(index="day", columns="hour", values="pm25_spku", aggfunc="mean")
    hm = hm.reindex([d for d in D.DAYS_ID.values() if d in hm.index])
    fig = px.imshow(hm, aspect="auto", color_continuous_scale=[[0, "#2E9E5B"], [.35, "#E9C23A"], [.6, "#F28C28"], [1, "#D7263D"]],
                    labels=dict(x="Jam", y="", color="µg/m³"))
    c1.plotly_chart(style(fig, 330, False).update_layout(title="Rata-rata PM2.5 SPKU per hari × jam"), width="stretch")
    rate = A.high_hours(df)
    fig = go.Figure(go.Bar(x=rate.index, y=rate.values, marker_color=np.where(rate.values >= 50, "#D7263D", "#9FB3C8")))
    c2.plotly_chart(style(fig, 330, False).update_layout(title="% hari dengan PM2.5 > 55,4 per jam")
                    .update_xaxes(dtick=3, title="Jam"), width="stretch")

    st.subheader("Rekomendasi tindakan")
    rec = recommendations(f)
    for title, body, kind in rec:
        insight(f"<b>{title}</b><br>{body}", kind)

    st.subheader("Unduh hasil analisis")
    report = build_report(f, qa, rec)
    st.download_button("⬇️ Unduh ringkasan analisis (Excel)", report, "hasil_analisis_kualitas_udara.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def strip_html(s):
    import re
    return re.sub("<[^>]+>", "", s)


def build_report(f, qa, rec):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame({"Pertanyaan": [q for q, _ in qa], "Jawaban": [strip_html(a) for _, a in qa]}).to_excel(xw, sheet_name="Ringkasan", index=False)
        pd.DataFrame({"Rekomendasi": [t for t, _, _ in rec], "Dasar data": [strip_html(b) for _, b, _ in rec]}).to_excel(xw, sheet_name="Rekomendasi", index=False)
        A.pollutant_summary(df, [c for c in D.POLLUTANTS if c in df]).to_excel(xw, sheet_name="Statistik polutan", index=False)
        pd.DataFrame([{"Perbandingan": n, **{k: v for k, v in (A.agreement(df, a, b) or {}).items()}}
                      for n, (a, b) in PAIRS.items()]).to_excel(xw, sheet_name="SPKU vs LCS", index=False)
        f["corr"].to_excel(xw, sheet_name="Korelasi PM2.5", index=False)
        hp = df.groupby("hour")[[c for c in D.POLLUTANTS if c in df]].mean().round(2)
        hp.rename(columns=label).to_excel(xw, sheet_name="Profil per jam")
        df.drop(columns=["date"]).rename(columns=label).to_excel(xw, sheet_name="Data bersih", index=False)
    return buf.getvalue()


# ================================================================== HALAMAN 7
def page_data():
    st.subheader("Struktur file Excel")
    st.dataframe(D.profile_sheets(sheets), width="stretch", hide_index=True)
    st.subheader("Log pembersihan & sinkronisasi")
    st.markdown("\n".join(f"- {l}" for l in CLEAN_LOG))
    st.markdown("- Kolom kosong total (pemisah) dibuang; semua sheet diselaraskan ke jam penuh berdasarkan "
                "**waktu (WIB)** sebagai kunci penggabungan.\n- Nilai kosong **tidak diimputasi**; setiap analisis "
                "memakai pasangan data yang tersedia (pairwise) agar tidak memunculkan data buatan.\n- Outlier "
                "ditandai dengan metode IQR tetapi **tidak dibuang**, karena lonjakan polusi adalah informasi penting, "
                "bukan galat. Yang dibuang hanya nilai di luar rentang fisik yang mustahil.")
    c1, c2 = st.columns(2)
    c1.markdown("**Variabel, satuan, dan missing value**")
    c1.dataframe(D.missing_table(DF_ALL), width="stretch", hide_index=True)
    c2.markdown("**Deteksi outlier (IQR 1,5×)**")
    c2.dataframe(D.outlier_table(DF_ALL), width="stretch", hide_index=True)
    k = st.columns(4)
    kpi(k[0], "Periode", f"{DF_ALL['time'].min():%d/%m} – {DF_ALL['time'].max():%d/%m/%Y}",
        f"{DF_ALL['time'].dt.date.nunique()} hari kalender")
    kpi(k[1], "Jumlah observasi", f"{len(DF_ALL)} jam", "resolusi per jam")
    kpi(k[2], "Duplikat timestamp", "0" if not any("duplikat" in l for l in CLEAN_LOG) else "ada", "lihat log")
    kpi(k[3], "Variabel numerik", str(len([c for c in D.VARS if c in DF_ALL])), "SPKU + LCS")

    st.subheader("Detail nilai pengukuran (sesuai filter)")
    cols = st.multiselect("Kolom", [c for c in D.VARS if c in df],
                          default=["pm25_spku", "pm25_valid", "pm25_raw", "temp_spku", "rh_raw", "co", "no2"],
                          format_func=label)
    view = df[["time", "day"] + cols + ["kategori", "dominant"]].copy()
    view["dominant"] = view["dominant"].map(label)
    out = view.rename(columns={**{c: f"{label(c)} ({unit(c)})" for c in cols}, "time": "Waktu (WIB)", "day": "Hari",
                               "kategori": "Kategori ISPU", "dominant": "Polutan penentu"})
    st.dataframe(out, width="stretch", hide_index=True, height=420)
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Unduh data terfilter (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                       "data_kualitas_udara_terfilter.csv", "text/csv")
    bx = io.BytesIO()
    out.to_excel(bx, index=False)
    c2.download_button("⬇️ Unduh data terfilter (Excel)", bx.getvalue(), "data_kualitas_udara_terfilter.xlsx")


# ================================================================== router
{"Overview Kualitas Udara": page_overview, "Analisis Polutan": page_pollutants,
 "Perbandingan SPKU vs LCS": page_compare, "Pola Lingkungan": page_environment,
 "Analisis Statistik": page_stats, "Informasi & Rekomendasi": page_info,
 "Data & Kualitas Data": page_data}[page]()

st.sidebar.markdown("---")
st.sidebar.caption("Ringkasan otomatis: rata-rata PM2.5 SPKU "
                   f"{F['pm_mean']:.1f} µg/m³ ({F['cat_mean']}), {F['exceed_pct']:.0f}% jam > 55,4 µg/m³, "
                   f"puncak rata-rata pukul {F['peak']['peak_hour']:02d}:00.")
