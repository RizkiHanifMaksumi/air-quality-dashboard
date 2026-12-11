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

NAVY, BLUE, SKY, GREY = "#14213D", "#1F4E8C", "#3A8DDE", "#6B7A90"
SERIES = {"SPKU": NAVY, "LCS Raw": "#E07A2E", "LCS Valid": SKY}
PRIO = {"Tinggi": "#D7263D", "Sedang": "#F28C28", "Rendah": "#2E9E5B"}
FONT = "Plus Jakarta Sans, Segoe UI, Helvetica, Arial, sans-serif"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown {{ font-family: {FONT}; }}
.stApp {{ background: linear-gradient(180deg, #E9F1FA 0%, #F6F9FC 320px); }}
.block-container {{ padding-top: 1.2rem; max-width: 1300px; }}
section[data-testid="stSidebar"] {{ background: {NAVY}; }}
section[data-testid="stSidebar"] * {{ color: #E8EDF5 !important; }}
section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] [data-baseweb="select"] * {{ color: {NAVY} !important; }}
.hero {{ border-radius: 18px; padding: 1.5rem 1.8rem; color: #fff; margin-bottom: 1.1rem;
  background:
   radial-gradient(circle at 88% 22%, rgba(255,255,255,.20) 0, transparent 9%),
   radial-gradient(circle at 78% 72%, rgba(255,255,255,.12) 0, transparent 16%),
   radial-gradient(circle at 95% 80%, rgba(255,255,255,.16) 0, transparent 7%),
   radial-gradient(circle at 60% 25%, rgba(255,255,255,.08) 0, transparent 12%),
   linear-gradient(115deg, {NAVY} 0%, {BLUE} 62%, {SKY} 100%); }}
.hero h1 {{ font-size: 1.7rem; font-weight: 800; letter-spacing: -.01em; margin: 0; color: #fff; }}
.hero p {{ margin: .3rem 0 .7rem; opacity: .88; font-size: .95rem; }}
.pill {{ display: inline-block; background: rgba(255,255,255,.16); border-radius: 99px; padding: .15rem .75rem;
  font-size: .8rem; margin-right: .4rem; }}
.card {{ background: #fff; border-radius: 14px; padding: .9rem 1.1rem; height: 100%;
  box-shadow: 0 1px 3px rgba(20,33,61,.08), 0 8px 20px rgba(20,33,61,.04); }}
.card .t {{ font-size: .78rem; color: {GREY}; font-weight: 600; }}
.card .v {{ font-size: 1.5rem; font-weight: 800; color: {NAVY}; line-height: 1.25; margin-top: .15rem; }}
.card .s {{ font-size: .78rem; color: {GREY}; margin-top: .1rem; }}
.note {{ background: #fff; border-left: 5px solid {BLUE}; border-radius: 10px; padding: .75rem 1rem; margin: .5rem 0 1rem;
  color: {NAVY}; font-size: .93rem; line-height: 1.55; box-shadow: 0 1px 3px rgba(20,33,61,.06); }}
.note.warn {{ border-left-color: #F28C28; }} .note.bad {{ border-left-color: #D7263D; }} .note.good {{ border-left-color: #2E9E5B; }}
.note .k {{ font-size: .7rem; letter-spacing: .08em; font-weight: 800; color: {GREY}; display: block; margin-bottom: .15rem; }}
.chip {{ display: inline-block; padding: .08rem .6rem; border-radius: 99px; color: #fff; font-size: .78rem; font-weight: 700; }}
.rec {{ background: #fff; border-radius: 14px; border-left: 6px solid {BLUE}; padding: .9rem 1.1rem; margin-bottom: .8rem;
  box-shadow: 0 1px 3px rgba(20,33,61,.08), 0 8px 20px rgba(20,33,61,.04); color: {NAVY}; font-size: .92rem; line-height: 1.55; }}
.rec .h {{ font-size: 1.02rem; font-weight: 800; margin-bottom: .2rem; }}
.rec .m {{ color: {GREY}; font-size: .82rem; margin-bottom: .35rem; }}
.rec .l {{ color: {GREY}; font-size: .8rem; margin-top: .3rem; }}
h2, h3 {{ color: {NAVY}; letter-spacing: -.01em; }}
button[data-baseweb="tab"] {{ font-weight: 600; }}
</style>""", unsafe_allow_html=True)

EN_ID = {"Monday": "Senin", "Tuesday": "Selasa", "Wednesday": "Rabu", "Thursday": "Kamis", "Friday": "Jumat",
         "Saturday": "Sabtu", "Sunday": "Minggu", "Mon": "Sen", "Tue": "Sel", "Wed": "Rab", "Thu": "Kam",
         "Fri": "Jum", "Sat": "Sab", "Sun": "Min", "May": "Mei", "Aug": "Agu", "Oct": "Okt", "Dec": "Des"}


def loc(s):
    """Hari/bulan ke Bahasa Indonesia; desimal pakai koma (kecuali 'PM2.5')."""
    s = re.sub(r"\b(" + "|".join(EN_ID) + r")\b", lambda m: EN_ID[m.group(1)], str(s))
    return re.sub(r"(?<!PM\d)(?<=\d)\.(?=\d)", ",", s)


def fmt(v, d=1):
    return "–" if v is None or pd.isna(v) else f"{v:.{d}f}".replace(".", ",")


def pname(p):
    return label(p).replace(" SPKU", "")


def tint(hex_, a=.72):
    r, g, b = (int(hex_[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgb({int(r + (255 - r) * a)},{int(g + (255 - g) * a)},{int(b + (255 - b) * a)})"


def card(col, title, value, sub=""):
    col.markdown(f'<div class="card"><div class="t">{loc(title)}</div><div class="v">{loc(value)}</div>'
                 f'<div class="s">{loc(sub)}</div></div>', unsafe_allow_html=True)


def note(text, kind="", key="INTINYA"):
    st.markdown(f'<div class="note {kind}"><span class="k">{key}</span>{loc(text)}</div>', unsafe_allow_html=True)


def chip(cat):
    return f'<span class="chip" style="background:{A.CAT_COLORS.get(cat, GREY)}">{cat}</span>'


def style(fig, h=360, legend=True):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=36, b=10), font=dict(family=FONT, color=NAVY),
                      plot_bgcolor="#fff", paper_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
                      separators=",.", showlegend=legend, legend=dict(orientation="h", y=1.1, x=0) if legend else None)
    fig.update_xaxes(gridcolor="#EEF1F5")
    fig.update_yaxes(gridcolor="#EEF1F5")
    return fig


def show(fig, h=360, legend=True):
    st.plotly_chart(style(fig, h, legend), width="stretch")


def pm_bands(fig, ymax):
    bps = A.ISPU_BP["pm25_spku"]
    for (lo, hi), (_, name, color, _) in zip(zip(bps[:-1], bps[1:]), A.CATEGORIES):
        if lo > ymax:
            break
        fig.add_hrect(y0=lo, y1=min(hi, ymax * 1.05), fillcolor=color, opacity=.09, line_width=0,
                      annotation_text=name, annotation_position="top left", annotation_font=dict(size=10, color=color))
    return fig


def gauge(v):
    top = max(150.4, float(np.ceil(v * 1.15 / 10) * 10))
    bps = A.ISPU_BP["pm25_spku"]
    steps = [{"range": [lo, min(hi, top)], "color": tint(A.CAT_COLORS[n])}
             for (lo, hi), n in zip(zip(bps[:-1], bps[1:]), A.CAT_ORDER) if lo < top]
    fig = go.Figure(go.Indicator(mode="gauge+number", value=v, number={"suffix": " µg/m³", "font": {"size": 32, "color": NAVY}},
                                 gauge={"axis": {"range": [0, top], "tickcolor": GREY}, "bar": {"color": NAVY, "thickness": .28},
                                        "bgcolor": "#fff", "borderwidth": 0, "steps": steps}))
    fig.update_layout(height=190, margin=dict(l=20, r=20, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT), separators=",.")
    return fig


def pm_col(source, variant):
    return "pm25_spku" if source == "SPKU" else ("pm25_raw" if variant == "Raw" else "pm25_valid")


def env_cols(source, variant):
    return ("temp_spku", "rh_spku") if source == "SPKU" else ("temp_lcs", "rh_raw" if variant == "Raw" else "rh_valid")


# ------------------------------------------------------------------ data
DATA_DIR = Path(__file__).parent / "data"


@st.cache_data(show_spinner="Membaca dan membersihkan data…")
def load(file_bytes: bytes, imputasi: bool):
    sheets = D.load_raw(io.BytesIO(file_bytes))
    df0, log = D.build_dataset(sheets)
    df, filled = (D.impute(df0) if imputasi else (df0, {}))
    if filled:
        log.append("Imputasi (interpolasi waktu + median ujung): " +
                   ", ".join(f"{label(c)} {n} sel" for c, n in filled.items()) + ".")
    return sheets, A.add_ispu(df0), A.add_ispu(df), log


st.sidebar.markdown("## 🌫️ Air Quality\nKelapa Gading, Jakarta")
page = st.sidebar.radio("Halaman", ["Overview", "Analisis Polutan", "SPKU vs LCS", "Pola Lingkungan",
                                    "Analisis Statistik", "Informasi & Rekomendasi", "Data & Kualitas Data"],
                        label_visibility="collapsed")
files = sorted(DATA_DIR.glob("*.xlsx"))
with st.sidebar.expander("📂 Data & imputasi"):
    up = st.file_uploader("Ganti file Excel (opsional)", type=["xlsx"])
    imp = st.radio("Data kosong", ["Biarkan kosong", "Imputasi (seperti laporan)"],
                   help="Imputasi: interpolasi linear berbasis waktu, median untuk ujung deret.") != "Biarkan kosong"
if up is not None:
    raw_bytes = up.getvalue()
elif files:
    raw_bytes = files[0].read_bytes()
else:
    st.error("Letakkan file Excel di folder `data/` atau unggah lewat sidebar.")
    st.stop()
sheets, DF_RAW, DF_ALL, CLEAN_LOG = load(raw_bytes, imp)

dmin, dmax = DF_ALL["time"].min().date(), DF_ALL["time"].max().date()
with st.sidebar.expander("⚙️ Filter", expanded=True):
    dr = st.date_input("Rentang tanggal", (dmin, dmax), min_value=dmin, max_value=dmax)
    hr = st.slider("Rentang jam", 0, 23, (0, 23))
    source = st.radio("Sumber data utama", ["SPKU", "LCS"], horizontal=True)
    variant = st.radio("Varian LCS", ["Valid", "Raw"], horizontal=True)
    pol_opts = [c for c in D.POLLUTANTS if c in DF_ALL]
    pols = st.multiselect("Parameter polutan", pol_opts, default=pol_opts, format_func=label)
d0, d1 = (dr if isinstance(dr, tuple) and len(dr) == 2 else (dmin, dmax))

df = DF_ALL[(DF_ALL["time"].dt.date >= d0) & (DF_ALL["time"].dt.date <= d1) & DF_ALL["hour"].between(*hr)].copy()
if len(df) < 10:
    st.warning("Data hasil filter terlalu sedikit (< 10 jam). Perluas rentang filter di sidebar.")
    st.stop()
PM = pm_col(source, variant)
T, RH = env_cols(source, variant)
SRC_NAME = "SPKU" if source == "SPKU" else f"LCS {variant}"

PERIOD_TXT = loc(f"{df['time'].min():%d %b} – {df['time'].max():%d %b %Y}")
st.markdown(f"""<div class="hero"><h1>AIR QUALITY MONITORING & ANALYTICS DASHBOARD</h1>
<p>Monitoring, Evaluasi, dan Analisis Kualitas Udara Berbasis Data SPKU dan Low-Cost Sensor (LCS)</p>
<span class="pill">📍 Kelapa Gading, Jakarta</span>
<span class="pill">🗓 {PERIOD_TXT}</span>
<span class="pill">⏱ {len(df)} jam · {SRC_NAME}</span>
<span class="pill">{'Imputasi aktif' if imp else 'Tanpa imputasi'}</span></div>""", unsafe_allow_html=True)


# ================================================================== temuan inti
def core_findings(d):
    f = {}
    pm = d["pm25_spku"].dropna()
    f["pm_mean"] = pm.mean()
    f["cat_mean"] = A.pm25_category(f["pm_mean"])[0]
    f["share"] = (pm.apply(lambda v: A.pm25_category(v)[0]).value_counts(normalize=True)
                  .reindex(A.CAT_ORDER).fillna(0) * 100)
    f["exceed_pct"] = (pm > 55.4).mean() * 100
    f["peak"] = A.peak_info(d, "pm25_spku")
    rate = A.high_hours(d)
    f["rate"] = rate
    f["risk_hours"] = [int(h) for h in rate[rate >= 50].index]
    f["safe_hours"] = [int(h) for h in rate[rate <= 20].index]
    f["dominant"] = d["dominant"].value_counts(normalize=True) * 100
    f["ispu_mean"] = {p: d[p].apply(lambda v: A.ispu(v, p)).mean() for p in A.ISPU_BP if p in d}
    f["m_raw"] = A.agreement(d, "pm25_spku", "pm25_raw")
    f["m_valid"] = A.agreement(d, "pm25_spku", "pm25_valid")
    f["period_mean"] = d.groupby("period", observed=True)["pm25_spku"].mean()
    f["period_bad"] = d.groupby("period", observed=True)["pm25_spku"].apply(lambda s: (s.dropna() > 55.4).mean() * 100)
    f["day_mean"] = d.groupby(["date", "day"])["pm25_spku"].mean()
    f["corr"] = A.pearson_table(d, "pm25_spku", ["temp_spku", "rh_spku", "rh_raw", "wind", "co", "no2", "so2", "o3"])
    f["eps"] = A.episodes(d)
    f["rh_gap"] = (d["rh_raw"] - d["rh_spku"]).mean()
    f["welch"] = A.welch_test(d, "pm25_spku", "day_type", "Hari kerja", "Akhir pekan")
    f["ac"] = A.autocorr(d, "pm25_spku")
    return f


F = core_findings(df)
CAL = A.calibrate_models(DF_ALL)


def tab_note(text, kind=""):
    note(text, kind, key="INTERPRETASI")


# ================================================================== 1. OVERVIEW
def page_overview():
    s = df[PM].dropna()
    last = df.dropna(subset=[PM]).iloc[-1]
    cat, color, advice = A.pm25_category(last[PM])
    c1, c2 = st.columns([1, 1.7])
    with c1:
        last_t = loc(f"{last['time']:%a %d %b %H:%M}")
        with st.container(border=True):
            st.caption(f"Kondisi terkini · {SRC_NAME} · {last_t} WIB")
            st.plotly_chart(gauge(last[PM]), width="stretch")
            st.markdown(f"{chip(cat)}<div style='margin-top:.4rem;color:{GREY};font-size:.85rem'>{advice}</div>", unsafe_allow_html=True)
    with c2:
        k = st.columns(3)
        card(k[0], f"Rata-rata PM2.5", f"{fmt(s.mean())} µg/m³", chip(A.pm25_category(s.mean())[0]))
        card(k[1], "PM2.5 tertinggi", f"{fmt(s.max())} µg/m³", f"{df.loc[s.idxmax(), 'time']:%a %d/%m %H:%M}")
        card(k[2], "PM2.5 terendah", f"{fmt(s.min())} µg/m³", f"{df.loc[s.idxmin(), 'time']:%a %d/%m %H:%M}")
        st.write("")
        k = st.columns(3)
        card(k[0], "Rata-rata suhu", f"{fmt(df[T].mean())} °C", f"{fmt(df[T].min())}–{fmt(df[T].max())} °C")
        card(k[1], "Rata-rata kelembapan", f"{fmt(df[RH].mean())} %", f"{fmt(df[RH].min())}–{fmt(df[RH].max())} %")
        card(k[2], "Jumlah data", f"{s.size} jam", f"dari {len(df)} jam terfilter")
    pk = A.peak_info(df, PM)
    exceed = (s > 55.4).mean() * 100
    note(f"Rata-rata PM2.5 ({SRC_NAME}) <b>{fmt(s.mean())} µg/m³</b> ({A.pm25_category(s.mean())[0]}). "
         f"<b>{fmt(exceed, 0)}%</b> jam melewati 55,4 µg/m³. Puncak {pk['t_max']:%A %d %b %H:%M} ({fmt(pk['max'])} µg/m³); "
         f"rata-rata jam terburuk pukul {pk['peak_hour']:02d}:00, terbaik pukul {pk['low_hour']:02d}:00.",
         "bad" if s.mean() > 55.4 else "warn" if s.mean() > 15.5 else "good")

    cmp = st.toggle("Bandingkan SPKU dan LCS", value=False)
    cols = [("pm25_spku", "SPKU"), (pm_col("LCS", variant), f"LCS {variant}")] if cmp else [(PM, SRC_NAME)]
    t1, t2, t3, t4 = st.tabs(["📈 Tren PM2.5", "🌡 Suhu & Kelembapan", "📅 Ringkasan Harian", "🎨 Proporsi Kategori"])
    with t1:
        fig = go.Figure([go.Scatter(x=df["time"], y=df[c], name=n, line=dict(color=SERIES.get(n, NAVY), width=2)) for c, n in cols])
        pm_bands(fig, df[[c for c, _ in cols]].max().max())
        show(fig.update_yaxes(title="PM2.5 (µg/m³)"), 380)
        tab_note("Garis menunjukkan perubahan PM2.5 tiap jam; latar berwarna adalah kategori mutu udara. "
                 "Bagian garis yang masuk area oranye atau merah adalah jam dengan kualitas udara tidak sehat.")
    with t2:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=df["time"], y=df[T], name=label(T), line=dict(color="#D7263D")), secondary_y=False)
        fig.add_trace(go.Scatter(x=df["time"], y=df[RH], name=label(RH), line=dict(color=BLUE)), secondary_y=True)
        fig.update_yaxes(title_text="Suhu (°C)", secondary_y=False)
        fig.update_yaxes(title_text="Kelembapan (%)", secondary_y=True)
        show(fig, 340)
        r = df[[T, RH]].corr().iloc[0, 1]
        tab_note(f"Suhu dan kelembapan bergerak {'berlawanan' if r < 0 else 'searah'} (r = {r:.2f}). "
                 + ("Siang yang panas diikuti udara lebih kering, pola harian khas daerah tropis." if r < -.3
                    else "Tidak tampak siklus harian berlawanan yang tegas."))
    with t3:
        fig = go.Figure()
        for c, n in cols:
            dd = df.groupby(["date", "day"])[c].agg(["mean", "max"]).reset_index()
            x = [f"{pd.Timestamp(a):%d/%m} ({b[:3]})" for a, b in zip(dd["date"], dd["day"])]
            fig.add_trace(go.Bar(x=x, y=dd["mean"], name=f"Rata-rata {n}", marker_color=SERIES.get(n, NAVY),
                                 text=dd["mean"].round(1), textposition="outside"))
            fig.add_trace(go.Scatter(x=x, y=dd["max"], name=f"Maks {n}", mode="lines+markers",
                                     line=dict(dash="dash", color=SERIES.get(n, NAVY))))
        show(fig.update_layout(barmode="group").update_yaxes(title="PM2.5 (µg/m³)"), 360)
        dm = df.groupby(["date", "day"])[PM].mean()
        w, b = dm.idxmax(), dm.idxmin()
        tab_note(f"Batang = rata-rata harian, garis putus-putus = puncak sesaat. Hari terburuk {w[1]} {w[0]:%d/%m} "
                 f"({fmt(dm.max())} µg/m³), hari terbersih {b[1]} {b[0]:%d/%m} ({fmt(dm.min())} µg/m³). "
                 "Hari terakhir bisa belum lengkap 24 jam.")
    with t4:
        share = s.apply(lambda v: A.pm25_category(v)[0]).value_counts(normalize=True).reindex(A.CAT_ORDER).fillna(0) * 100
        fig = go.Figure(go.Bar(x=share.values, y=share.index, orientation="h", marker_color=[A.CAT_COLORS[c] for c in share.index],
                               text=[f"{v:.0f}%" for v in share.values], textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        show(fig.update_xaxes(title="% jam", range=[0, 110]), 300, False)
        tab_note("Persentase jam pada tiap kategori. Titik batas mengikuti ISPU PM2.5 (Permen LHK P.14/2020) yang "
                 "diterapkan pada data per jam sebagai pendekatan; ISPU resmi memakai rata-rata 24 jam.")


# ================================================================== 2. POLUTAN
def page_pollutants():
    if not pols:
        st.info("Pilih minimal satu parameter polutan di sidebar (⚙️ Filter).")
        return
    ip = [p for p in pols if p in A.ISPU_BP]
    if ip:
        im = pd.Series({p: df[f"ispu_{p}"].mean() for p in ip}).sort_values()
        top = im.index[-1]
        dom = df["dominant"].value_counts(normalize=True) * 100
        note(f"<b>{pname(top)}</b> adalah polutan yang paling perlu diperhatikan: sub-indeks ISPU rata-rata "
             f"{im.iloc[-1]:.0f} ({A.ispu_category(im.iloc[-1])[0]}), penentu indeks pada {dom.get(top, 0):.0f}% jam. "
             + " ".join(f"{pname(p)} {im[p]:.0f} ({A.ispu_category(im[p])[0]})." for p in im.index[:-1][::-1]),
             "bad" if im.iloc[-1] > 100 else "warn")
    t1, t2, t3, t4 = st.tabs(["📋 Ringkasan", "📈 Tren", "🕐 Per Jam", "⚠️ Polutan Dominan"])
    with t1:
        summ = A.pollutant_summary(df, pols)
        summ["Waktu maks"] = summ["Waktu maks"].map(loc)
        st.dataframe(summ, width="stretch", hide_index=True)
        tab_note("Rata-rata dan median dibandingkan untuk melihat pengaruh lonjakan: jika rata-rata jauh di atas median, "
                 "ada jam-jam dengan konsentrasi sangat tinggi. CV (%) menunjukkan seberapa fluktuatif parameter itu.")
    with t2:
        fig = make_subplots(rows=len(pols), cols=1, shared_xaxes=True, vertical_spacing=.03,
                            subplot_titles=[f"{label(p)} ({unit(p)})" for p in pols])
        for i, p in enumerate(pols, 1):
            fig.add_trace(go.Scatter(x=df["time"], y=df[p], name=label(p), line=dict(width=1.6, color=px.colors.qualitative.Dark2[i % 8])), row=i, col=1)
            hi = df[p] > df[p].quantile(.9)
            fig.add_trace(go.Scatter(x=df.loc[hi, "time"], y=df.loc[hi, p], mode="markers", name="> persentil 90",
                                     marker=dict(color="#D7263D", size=5), showlegend=(i == 1)), row=i, col=1)
        show(fig, 165 * len(pols) + 60)
        lines = [f"{pname(p)} memuncak rata-rata pukul {A.peak_info(df, p)['peak_hour']:02d}:00 (maks "
                 f"{fmt(A.peak_info(df, p)['max'])} {unit(p)}, {A.peak_info(df, p)['t_max']:%a %d/%m %H:%M})" for p in pols]
        tab_note("Titik merah = jam dengan konsentrasi di atas persentil ke-90 (periode peningkatan). " + "; ".join(lines) + ".")
    with t3:
        c1, c2 = st.columns(2)
        norm = c1.toggle("Samakan skala (z-score)", value=True)
        prof = df.groupby("hour")[pols].mean()
        if norm:
            prof = (prof - prof.mean()) / prof.std()
        fig = go.Figure([go.Scatter(x=prof.index, y=prof[p], name=label(p), mode="lines+markers") for p in pols])
        show(fig.update_xaxes(title="Jam", dtick=2).update_yaxes(title="z-score" if norm else "Konsentrasi"), 340)
        pick = st.selectbox("Heatmap jam × tanggal untuk", pols, format_func=label)
        hm = df.pivot_table(index="date", columns="hour", values=pick, aggfunc="mean")
        show(px.imshow(hm, aspect="auto", color_continuous_scale="YlOrRd", labels=dict(x="Jam", y="Tanggal", color=unit(pick))), 330, False)
        tab_note("Grafik atas membandingkan pola harian antar polutan (z-score menyamakan satuan). Heatmap menunjukkan "
                 "jam dan tanggal tepat terjadinya konsentrasi tinggi (warna lebih gelap = lebih tinggi).")
    with t4:
        if not ip:
            st.info("Pilih PM2.5, CO, SO2, NO2, atau O3 untuk melihat sub-indeks ISPU.")
        else:
            c1, c2 = st.columns(2)
            fig = go.Figure(go.Bar(x=im.values, y=[pname(p) for p in im.index], orientation="h",
                                   marker_color=[A.ispu_category(v)[1] for v in im.values],
                                   text=[f"{v:.0f}" for v in im.values], textposition="outside"))
            fig.add_vline(x=100, line_dash="dash", line_color="#F28C28")
            c1.plotly_chart(style(fig, 300, False).update_layout(title="Rata-rata sub-indeks ISPU"), width="stretch")
            fig = go.Figure(go.Pie(labels=[pname(p) for p in dom.index], values=dom.values, hole=.55))
            c2.plotly_chart(style(fig, 300).update_layout(title="Polutan penentu ISPU (% jam)"), width="stretch")
            tab_note("Satuan tiap polutan berbeda, sehingga dibandingkan lewat sub-indeks ISPU (garis putus-putus = batas "
                     "Sedang → Tidak Sehat). Polutan dengan sub-indeks tertinggi menentukan kategori udara.")
            if "co2" in pols:
                st.caption("CO2 berasal dari LCS dan tidak memiliki baku mutu ISPU; hanya indikator aktivitas pembakaran/ventilasi.")


# ================================================================== 3. SPKU vs LCS
PAIRS = {"PM2.5: SPKU vs LCS Raw": ("pm25_spku", "pm25_raw"), "PM2.5: SPKU vs LCS Valid": ("pm25_spku", "pm25_valid"),
         "Suhu: SPKU vs LCS": ("temp_spku", "temp_lcs"), "Kelembapan: SPKU vs LCS": ("rh_spku", "rh_raw")}


def page_compare():
    met = pd.DataFrame([{"Perbandingan": n, "n": m["n"], "MAE": m["MAE"], "RMSE": m["RMSE"], "MAPE (%)": m["MAPE"],
                         "Bias (LCS−SPKU)": m["Bias"], "Pearson r": m["r"], "R²": m["R2"], "Slope": m["slope"]}
                        for n, (a, b) in PAIRS.items() if (m := A.agreement(df, a, b))])
    mr, mv = F["m_raw"], F["m_valid"]
    if mr and mv:
        note(f"LCS <b>mengikuti pola</b> SPKU dengan baik (r Raw {mr['r']:.2f}, Valid {mv['r']:.2f}) tetapi nilainya "
             f"<b>lebih tinggi</b>: bias Raw {mr['Bias']:+.1f} dan Valid {mv['Bias']:+.1f} µg/m³. LCS cocok untuk memantau "
             "naik-turunnya kualitas udara, namun nilai absolutnya perlu dikoreksi.", "warn")
    t1, t2, t3, t4 = st.tabs(["📊 Metrik", "📈 Time Series & Scatter", "↕️ Selisih (Bias)", "🛠 Kalibrasi"])
    with t1:
        st.dataframe(met.style.format(precision=3), width="stretch", hide_index=True)
        fig = go.Figure(go.Bar(x=met["Perbandingan"], y=met["Pearson r"], marker_color=BLUE, text=met["Pearson r"].round(2), textposition="outside"))
        fig.add_hline(y=.7, line_dash="dash", line_color="#2E9E5B", annotation_text="r = 0,7")
        show(fig.update_yaxes(range=[min(0, met["Pearson r"].min() - .1), 1.1], title="Pearson r"), 280, False)
        tab_note("MAE/RMSE = besar galat rata-rata (semakin kecil semakin baik); bias = selisih rata-rata LCS − SPKU; "
                 "Pearson r = keselarasan pola (≥ 0,7 tergolong kuat); slope mendekati 1 berarti skala sebanding.")
    sel = st.session_state.get("pair", list(PAIRS)[0])
    with t2:
        sel = st.selectbox("Pasangan", list(PAIRS), key="pair")
        a, b = PAIRS[sel]
        m = A.agreement(df, a, b)
        c1, c2 = st.columns([1.5, 1])
        fig = go.Figure([go.Scatter(x=df["time"], y=df[a], name="SPKU", line=dict(color=NAVY)),
                         go.Scatter(x=df["time"], y=df[b], name=label(b), line=dict(color="#E07A2E"))])
        c1.plotly_chart(style(fig, 340).update_yaxes(title=unit(a)), width="stretch")
        d = df[[a, b, "time"]].dropna()
        lo, hi = d[[a, b]].min().min(), d[[a, b]].max().max()
        fig = go.Figure([go.Scatter(x=d[a], y=d[b], mode="markers", name="Data", marker=dict(color=BLUE, size=6, opacity=.6)),
                         go.Scatter(x=[lo, hi], y=[lo, hi], name="1:1", line=dict(dash="dash", color=GREY)),
                         go.Scatter(x=[lo, hi], y=[m["intercept"] + m["slope"] * lo, m["intercept"] + m["slope"] * hi],
                                    name="Regresi", line=dict(color="#D7263D"))])
        c2.plotly_chart(style(fig, 340).update_layout(hovermode="closest").update_xaxes(title="SPKU").update_yaxes(title="LCS"), width="stretch")
        txt = A.agreement_verdict(m, sel.split(":")[0])
        if a == "rh_spku":
            txt += (" Kelembapan SPKU jauh lebih rendah dan lebih berfluktuasi daripada LCS; selisih sebesar ini lebih "
                    "mungkin masalah sensor/pencatatan daripada perbedaan kondisi udara, sehingga perlu diverifikasi.")
        tab_note(txt)
    with t3:
        a, b = PAIRS[sel]
        err = df[b] - df[a]
        c1, c2 = st.columns(2)
        fig = go.Figure(go.Scatter(x=df["time"], y=err, line=dict(color=GREY)))
        fig.add_hline(y=0, line_color=NAVY)
        c1.plotly_chart(style(fig, 280, False).update_layout(title=f"Selisih LCS − SPKU ({sel.split(':')[0]})"), width="stretch")
        ep = df.assign(err=err).groupby("period", observed=True)["err"].mean()
        fig = go.Figure(go.Bar(x=[str(i) for i in ep.index], y=ep.values, marker_color=np.where(ep.values > 0, "#E07A2E", BLUE),
                               text=ep.round(1), textposition="outside"))
        c2.plotly_chart(style(fig, 280, False).update_layout(title="Rata-rata selisih per periode hari"), width="stretch")
        w = ep.abs().idxmax()
        tab_note(f"Penyimpangan LCS terbesar terjadi pada periode <b>{w}</b> (rata-rata {ep[w]:+.1f}). Penyimpangan yang "
                 "bergantung pada waktu biasanya terkait kelembapan atau suhu tinggi yang memengaruhi sensor optik.")
    with t4:
        if not CAL:
            st.info("Data tidak cukup untuk kalibrasi.")
        else:
            rows = [{"Model": "LCS Raw (tanpa kalibrasi)", "Persamaan": "—", **{k: CAL["raw_full"][k] for k in ("RMSE", "MAE", "Bias")},
                     "R²": np.nan, "MAE uji hold-out": CAL["raw_holdout"]["MAE"]}]
            for nm in ("SLR", "MLR"):
                rows.append({"Model": {"SLR": "SLR (Raw)", "MLR": "MLR (Raw + Suhu + RH)"}[nm], "Persamaan": CAL[nm]["eq"],
                             "RMSE": CAL[nm]["full"]["RMSE"], "MAE": CAL[nm]["full"]["MAE"], "Bias": CAL[nm]["full"]["Bias"],
                             "R²": CAL[nm]["full"]["R2"], "MAE uji hold-out": CAL[nm]["holdout"]["MAE"]})
            st.dataframe(pd.DataFrame(rows).style.format(precision=3, na_rep="—"), width="stretch", hide_index=True)
            d = CAL["data"]
            fig = go.Figure([go.Scatter(x=d["time"], y=d["pm25_spku"], name="SPKU", line=dict(color=NAVY, width=2.4)),
                             go.Scatter(x=d["time"], y=d["pm25_raw"], name="LCS Raw", line=dict(color="#E07A2E", width=1)),
                             go.Scatter(x=d["time"], y=CAL["SLR"]["pred"], name="SLR", line=dict(color=SKY, dash="dash")),
                             go.Scatter(x=d["time"], y=CAL["MLR"]["pred"], name="MLR", line=dict(color="#2E9E5B"))])
            show(fig.update_yaxes(title="PM2.5 (µg/m³)"), 340)
            s_, m_ = CAL["SLR"]["full"], CAL["MLR"]["full"]
            tab_note(f"Kolom RMSE/MAE/R² dihitung pada seluruh data (seperti laporan); <i>MAE uji hold-out</i> memakai model yang "
                     f"dilatih pada 70% data awal dan diuji pada 30% akhir sehingga lebih jujur. MLR menurunkan MAE dari "
                     f"{CAL['raw_full']['MAE']:.2f} menjadi {m_['MAE']:.2f} µg/m³ (RMSE turun {(1 - m_['RMSE'] / s_['RMSE']) * 100:.0f}% dibanding SLR) "
                     f"dan tetap {CAL['MLR']['holdout']['MAE']:.2f} pada data uji. Model berasal dari ±1 minggu data, perlu divalidasi pada periode lain.", "good")


# ================================================================== 4. POLA LINGKUNGAN
ENV = ["pm25_spku", "temp_spku", "rh_spku", "temp_lcs", "rh_raw", "wind", "co", "no2", "so2", "o3", "co2"]


def trend_fig(x, y, xl, yl):
    d = df[[x, y, "period"]].dropna()
    fig = px.scatter(d, x=x, y=y, color="period", opacity=.7, color_discrete_sequence=[NAVY, SKY, "#E9C23A", "#E07A2E"])
    k, c = np.polyfit(d[x], d[y], 1)
    xs = np.linspace(d[x].min(), d[x].max(), 20)
    fig.add_trace(go.Scatter(x=xs, y=k * xs + c, name="Tren linier", line=dict(color="#D7263D", width=2.5)))
    fig.update_layout(hovermode="closest", legend_title_text="")
    return style(fig, 340).update_xaxes(title=xl).update_yaxes(title=yl), k


def page_environment():
    cols = [c for c in ENV if c in df]
    cm = df[cols].corr()
    co = F["corr"].set_index("Variabel")
    strongest = co.index[0]
    note(f"Variabel yang paling erat hubungannya dengan PM2.5 adalah <b>{strongest}</b> (r = {co.loc[strongest, 'r Pearson']:.2f}, "
         f"{co.loc[strongest, 'Kekuatan']}). Suhu dan kelembapan hanya berhubungan {'lemah' if max(abs(cm.loc['temp_spku', 'pm25_spku']), abs(cm.loc['rh_raw', 'pm25_spku'])) < .3 else 'sedang'} "
         "dengan PM2.5 pada periode ini. Ingat: korelasi bukan bukti sebab-akibat.", "warn")
    t1, t2, t3, t4 = st.tabs(["🔥 Heatmap Korelasi", "🌡 Suhu & Kelembapan", "💨 Gas & Angin", "🕐 Pola Harian"])
    with t1:
        show(px.imshow(cm.round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                       x=[label(c) for c in cols], y=[label(c) for c in cols]), 540, False)
        tab_note("Merah = naik bersamaan, biru = berlawanan arah, putih = hampir tidak berhubungan. Perhatikan baris/kolom "
                 "PM2.5 SPKU untuk melihat parameter yang bergerak bersama PM2.5.")
    with t2:
        c1, c2 = st.columns(2)
        fig, k = trend_fig("temp_spku", "pm25_spku", "Suhu SPKU (°C)", "PM2.5 SPKU (µg/m³)")
        c1.plotly_chart(fig, width="stretch")
        r = cm.loc["temp_spku", "pm25_spku"]
        c1.markdown(f"**Suhu–PM2.5:** r = {r:.2f} ({A.r_strength(r)}); tiap +1 °C → {k:+.1f} µg/m³.")
        rhc = c2.radio("Kelembapan dari", ["LCS", "SPKU"], horizontal=True)
        rc = "rh_raw" if rhc == "LCS" else "rh_spku"
        fig, k = trend_fig(rc, "pm25_spku", f"{label(rc)} (%)", "PM2.5 SPKU (µg/m³)")
        c2.plotly_chart(fig, width="stretch")
        r2 = cm.loc[rc, "pm25_spku"]
        c2.markdown(f"**Kelembapan–PM2.5:** r = {r2:.2f} ({A.r_strength(r2)}); tiap +1% → {k:+.2f} µg/m³.")
        tab_note("Suhu rendah dan kelembapan tinggi biasanya terjadi malam–pagi saat udara stabil sehingga partikel "
                 "terperangkap; siang yang panas mencampur dan mengencerkan udara. "
                 + ("Pada data ini hubungan tersebut lemah, sehingga faktor lain (sumber emisi) lebih berperan."
                    if max(abs(r), abs(r2)) < .3 else "Hubungan ini cukup terlihat pada data."))
    with t3:
        xs = st.selectbox("Variabel sumbu-x", [c for c in ["co", "no2", "so2", "o3", "wind", "co2"] if c in df], format_func=label)
        c1, c2 = st.columns([1.3, 1])
        fig, k = trend_fig(xs, "pm25_spku", f"{label(xs)} ({unit(xs)})", "PM2.5 SPKU (µg/m³)")
        c1.plotly_chart(fig, width="stretch")
        ct = F["corr"]
        fig = go.Figure(go.Bar(y=ct["Variabel"], x=ct["r Pearson"], orientation="h", marker_color=np.where(ct["r Pearson"] > 0, "#E07A2E", BLUE),
                               text=ct["r Pearson"], textposition="outside"))
        fig.update_yaxes(autorange="reversed")
        c2.plotly_chart(style(fig, 340, False).update_layout(title="Korelasi dengan PM2.5").update_xaxes(range=[-1, 1]), width="stretch")
        mech = {"CO": "sama-sama hasil pembakaran (kendaraan) sehingga wajar naik bersama",
                "NO2": "terutama dari emisi kendaraan",
                "O3": "polutan sekunder yang terbentuk saat siang terik ketika PM2.5 justru terencerkan",
                "Kecepatan angin": "angin menyebarkan partikel sehingga cenderung menurunkan PM2.5",
                "SO2": "terkait pembakaran bahan bakar bersulfur"}
        tab_note("<br>".join(f"<b>{n}</b> r = {co.loc[n, 'r Pearson']:.2f} ({co.loc[n, 'Kekuatan']}) — {m}." for n, m in mech.items() if n in co.index))
    with t4:
        pc = [c for c in ["pm25_spku", "temp_spku", "rh_raw", "wind", "co", "o3"] if c in df]
        prof = df.groupby("hour")[pc].mean()
        prof = (prof - prof.mean()) / prof.std()
        fig = go.Figure([go.Scatter(x=prof.index, y=prof[c], name=label(c), line=dict(width=3.5 if c == "pm25_spku" else 1.8)) for c in pc])
        show(fig.update_xaxes(title="Jam", dtick=2).update_yaxes(title="z-score"), 340)
        tab_note("Semua parameter disamakan skalanya (z-score) untuk melihat kapan masing-masing naik dan turun. "
                 "<b>Korelasi bukan sebab-akibat:</b> suhu, kelembapan, angin, dan PM2.5 sama-sama dikendalikan siklus harian "
                 "(radiasi matahari, ketinggian lapisan campuran, lalu lintas), sehingga bisa tampak berhubungan padahal "
                 "digerakkan faktor ketiga.", "warn")


# ================================================================== 5. STATISTIK
def h0h1(h0, h1):
    st.markdown(f"**H0:** {h0}  \n**H1:** {h1}")


def page_stats():
    st.caption(f"Taraf signifikansi α = 0,05 · data mengikuti filter ({len(df)} jam).")
    tabs = st.tabs(["1 Normalitas", "2 Pearson", "3 t-test", "4 ANOVA", "5 Chi-Square", "⚠️ Catatan Asumsi"])
    with tabs[0]:
        st.markdown("**Tujuan:** memeriksa apakah data berdistribusi normal untuk memilih uji parametrik atau nonparametrik (Shapiro–Wilk).")
        h0h1("data berdistribusi normal", "data tidak berdistribusi normal")
        cols = [c for c in ["pm25_spku", "pm25_valid", "pm25_raw", "temp_spku", "rh_raw", "co", "no2", "so2", "o3"] if c in df]
        nt = A.normality(df, cols)
        st.dataframe(nt.assign(**{"p-value": nt["p-value"].map(A.p_fmt)}), width="stretch", hide_index=True)
        pick = st.selectbox("Lihat distribusi", cols, format_func=label)
        s = df[pick].dropna()
        c1, c2 = st.columns(2)
        c1.plotly_chart(style(px.histogram(s, nbins=25, color_discrete_sequence=[BLUE]), 280, False), width="stretch")
        (osm, osr), (sl, ic, _) = stats.probplot(s)
        fig = go.Figure([go.Scatter(x=osm, y=osr, mode="markers", marker_color=BLUE), go.Scatter(x=osm, y=sl * osm + ic, line_color="#D7263D")])
        c2.plotly_chart(style(fig, 280, False).update_layout(title="Q-Q plot"), width="stretch")
        nn = nt[nt["Keputusan"].str.startswith("Tolak")]["Variabel"].tolist()
        note(f"{len(nn)} dari {len(nt)} variabel tidak normal ({', '.join(nn) if nn else '-'}). Untuk itu, hasil uji parametrik "
             "didampingi padanan nonparametrik (Spearman, Wilcoxon, Kruskal–Wallis).", key="INTERPRETASI")
    with tabs[1]:
        st.markdown("**Tujuan:** mengukur kekuatan dan arah hubungan linier PM2.5 SPKU dengan parameter lain.")
        h0h1("tidak ada hubungan linier (ρ = 0)", "ada hubungan linier (ρ ≠ 0)")
        ct = F["corr"]
        st.dataframe(ct.assign(**{"p-value": ct["p-value"].map(A.p_fmt)}), width="stretch", hide_index=True)
        sig = ct[ct["Signifikan"] == "Ya"]
        note("Hubungan signifikan dengan PM2.5: " + ("; ".join(f"{r['Variabel']} ({r['Kekuatan']}, r = {r['r Pearson']:.2f})" for _, r in sig.iterrows()) if len(sig) else "tidak ada")
             + ". Jika r Pearson dan ρ Spearman searah dan mirip, kesimpulan stabil walau data tidak normal.", key="INTERPRETASI")
    with tabs[2]:
        st.markdown("#### A. Paired t-test — LCS vs SPKU (jam yang sama)")
        st.markdown("**Tujuan:** menguji apakah rata-rata PM2.5 LCS berbeda dari SPKU. Data berpasangan (jam sama) → paired t-test; pembandingnya Wilcoxon.")
        h0h1("rata-rata selisih LCS − SPKU = 0", "rata-rata selisih LCS − SPKU ≠ 0")
        rows, texts = [], []
        for nm, b in [("LCS Raw", "pm25_raw"), ("LCS Valid", "pm25_valid")]:
            r = A.paired_test(df, "pm25_spku", b)
            rows.append({"Pasangan": f"SPKU vs {nm}", "n": r["n"], "Rata-rata selisih": round(r["mean_diff"], 2), "t": round(r["t"], 3),
                         "p (t-test)": A.p_fmt(r["p"]), "p (Wilcoxon)": A.p_fmt(r["p_w"]), "Cohen dz": round(r["cohen_dz"], 2), "Keputusan": A.decision(r["p"])})
            eff = "kecil" if abs(r["cohen_dz"]) < .5 else "sedang" if abs(r["cohen_dz"]) < .8 else "besar"
            texts.append(f"<b>{nm}</b>: {A.decision(r['p'])}; LCS rata-rata {'lebih tinggi' if r['mean_diff'] > 0 else 'lebih rendah'} {abs(r['mean_diff']):.1f} µg/m³ (efek {eff}).")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        note(" ".join(texts), key="INTERPRETASI")
        st.markdown("#### B. Independent t-test (Welch) — hari kerja vs akhir pekan")
        st.markdown("**Tujuan:** menguji apakah PM2.5 SPKU pada hari kerja berbeda dari akhir pekan. Dua kelompok jam berbeda → independent t-test (Welch, tanpa asumsi varians sama); pembandingnya Mann–Whitney.")
        h0h1("rata-rata PM2.5 hari kerja = akhir pekan", "rata-rata PM2.5 hari kerja ≠ akhir pekan")
        w = F["welch"]
        if w:
            k = st.columns(4)
            card(k[0], "Rata-rata hari kerja", f"{fmt(w['mx'])} µg/m³", f"n = {w['nx']}")
            card(k[1], "Rata-rata akhir pekan", f"{fmt(w['my'])} µg/m³", f"n = {w['ny']}")
            card(k[2], "t (Welch)", fmt(w["t"], 3), f"p = {A.p_fmt(w['p'])}")
            card(k[3], "Mann–Whitney", f"p = {A.p_fmt(w['p_u'])}", f"Cohen d = {w['d']:.2f}")
            note(f"{A.decision(w['p'])}: " + ("rata-rata PM2.5 hari kerja dan akhir pekan berbeda nyata." if w["p"] < .05 else
                 "tidak ada bukti perbedaan PM2.5 antara hari kerja dan akhir pekan. Catatan: akhir pekan hanya mencakup 2 hari (Minggu penuh dan Sabtu sebagian), sehingga daya ujinya terbatas."), key="INTERPRETASI")
        else:
            st.info("Kelompok hari kerja/akhir pekan pada filter ini kurang dari 5 jam.")
    with tabs[3]:
        st.markdown("**Tujuan:** menguji apakah rata-rata PM2.5 berbeda antar kelompok waktu, pada SPKU dan LCS Raw.")
        grp = st.radio("Kelompok", ["Periode hari", "Hari (≥ 20 jam data)"], horizontal=True)
        if grp == "Periode hari":
            gcol, d = "period", df
        else:
            cnt = df.groupby("day")["pm25_spku"].count()
            d, gcol = df[df["day"].isin(cnt[cnt >= 20].index)], "day"
        h0h1("rata-rata PM2.5 semua kelompok sama", "minimal satu kelompok berbeda")
        res = {n: A.anova_groups(d, c, gcol) for n, c in [("SPKU", "pm25_spku"), ("LCS Raw", "pm25_raw")]}
        if any(v is None for v in res.values()):
            st.info("Kelompok yang layak dibandingkan kurang dari dua pada filter ini.")
        else:
            st.dataframe(pd.DataFrame([{"Alat": n, "F": round(r["F"], 3), "p (ANOVA)": A.p_fmt(r["p"]), "Kruskal–Wallis H": round(r["H"], 3),
                                        "p (K–W)": A.p_fmt(r["p_kw"]), "Levene p": A.p_fmt(r["levene_p"]), "η²": round(r["eta2"], 3),
                                        "Keputusan": A.decision(r["p"])} for n, r in res.items()]), width="stretch", hide_index=True)
            dd = d.melt(id_vars=[gcol], value_vars=["pm25_spku", "pm25_raw"], var_name="Alat", value_name="PM2.5")
            dd["Alat"] = dd["Alat"].map({"pm25_spku": "SPKU", "pm25_raw": "LCS Raw"})
            fig = px.box(dd, x=gcol, y="PM2.5", color="Alat", color_discrete_map=SERIES)
            show(fig.update_xaxes(title="").update_yaxes(title="PM2.5 (µg/m³)"), 320)
            r = res["SPKU"]
            with st.expander("Rata-rata per kelompok & uji lanjut Tukey (SPKU)"):
                st.dataframe(r["summary"], width="stretch", hide_index=True)
                if r["tukey"] is not None:
                    st.dataframe(r["tukey"].assign(**{"p-value": r["tukey"]["p-value"].map(A.p_fmt)}), width="stretch", hide_index=True)
            hi, lo = r["summary"].sort_values("Rata-rata").iloc[-1], r["summary"].sort_values("Rata-rata").iloc[0]
            ok = "" if r["normal"] and r["levene_p"] >= .05 else f" Asumsi normalitas/homogenitas tidak sepenuhnya terpenuhi, keputusan dikonfirmasi Kruskal–Wallis ({A.decision(r['p_kw'])})."
            note(f"{A.decision(r['p'])} (p = {A.p_fmt(r['p'])}). Tertinggi: <b>{hi['Kelompok']}</b> ({hi['Rata-rata']} µg/m³), terendah: "
                 f"<b>{lo['Kelompok']}</b> ({lo['Rata-rata']} µg/m³); kelompok menjelaskan {r['eta2'] * 100:.0f}% variasi.{ok}", key="INTERPRETASI")
    with tabs[4]:
        st.markdown("**Tujuan (a):** menguji apakah kategori PM2.5 (≤ 55,4 vs > 55,4 µg/m³) berhubungan dengan periode hari.")
        h0h1("kategori PM2.5 independen terhadap periode hari", "kategori PM2.5 bergantung pada periode hari")
        d = df.dropna(subset=["pm25_spku"]).assign(kat=lambda x: np.where(x["pm25_spku"] > 55.4, "Tidak Sehat (>55,4)", "Baik/Sedang (≤55,4)"))
        res = A.chi_square(d, "period", "kat")
        if res:
            c1, c2 = st.columns(2)
            c1.markdown("Frekuensi teramati")
            c1.dataframe(res["table"], width="stretch")
            c2.markdown("Frekuensi harapan")
            c2.dataframe(res["expected"].round(1), width="stretch")
            k = st.columns(4)
            card(k[0], "χ²", fmt(res["chi2"], 3), f"df = {res['dof']}")
            card(k[1], "p-value", A.p_fmt(res["p"]), A.decision(res["p"]))
            card(k[2], "Cramér's V", fmt(res["cramer_v"], 3), "kekuatan asosiasi")
            card(k[3], "Sel harapan < 5", f"{res['low_pct']:.0f}%", "syarat ≤ 20%: " + ("terpenuhi" if res["valid"] else "tidak terpenuhi"))
            if res["valid"]:
                share = (res["table"].iloc[:, 1] / res["table"].sum(axis=1) * 100).round(0)
                note(f"{A.decision(res['p'])}: " + ("kejadian PM2.5 tinggi <b>bergantung</b> pada waktu. " if res["p"] < .05 else "tidak cukup bukti ketergantungan pada waktu. ")
                     + "Jam > 55,4 µg/m³: " + ", ".join(f"{i} {v:.0f}%" for i, v in share.items()) + ".", key="INTERPRETASI")
            else:
                note("Syarat frekuensi harapan tidak terpenuhi sehingga hasil tidak dijadikan dasar keputusan. Perluas rentang data.", "warn")
        st.markdown("---\n**Tujuan (b):** menguji kesepakatan klasifikasi LCS dengan SPKU (data berpasangan → McNemar + Cohen's κ).")
        h0h1("proporsi jam 'Tidak Sehat' menurut LCS = SPKU", "proporsinya berbeda")
        rows = []
        for nm, b in [("LCS Raw", "pm25_raw"), ("LCS Valid", "pm25_valid")]:
            r = A.mcnemar(df[["pm25_spku", b]].dropna().gt(55.4).astype(int), "pm25_spku", b)
            rows.append({"Pasangan": f"SPKU vs {nm}", "Kesepakatan (%)": round(r["agree"], 1), "LCS tinggi, SPKU tidak": r["b"],
                         "SPKU tinggi, LCS tidak": r["c"], "p McNemar": A.p_fmt(r["p"]), "Cohen κ": round(r["kappa"], 2), "Keputusan": A.decision(r["p"])})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        note(" ".join(f"<b>{r['Pasangan']}</b>: klasifikasi sama pada {r['Kesepakatan (%)']}% jam (κ = {r['Cohen κ']}); LCS memberi "
                      f"{r['LCS tinggi, SPKU tidak']} alarm berlebih dan melewatkan {r['SPKU tinggi, LCS tidak']} jam tinggi." for r in rows), key="INTERPRETASI")
    with tabs[5]:
        ac = F["ac"]
        k = st.columns(3)
        card(k[0], "Jumlah jam (n)", str(ac["n"]), "data per jam")
        card(k[1], "Autokorelasi lag-1 PM2.5", fmt(ac["r1"], 2), "PM2.5 jam ini mirip jam sebelumnya")
        card(k[2], "Perkiraan sampel efektif", f"≈ {ac['neff']:.0f} jam", "setelah memperhitungkan keterkaitan antar jam")
        note(f"Data per jam saling berkaitan (autokorelasi {ac['r1']:.2f}), padahal uji t, ANOVA, dan Pearson mengandaikan pengamatan independen. "
             f"Akibatnya jumlah data efektif jauh lebih kecil dari {ac['n']} dan <b>p-value cenderung terlalu kecil</b>. Karena itu, kesimpulan "
             "sebaiknya bertumpu pada ukuran efek (selisih rata-rata, r, η²) dan konsistensi pola, bukan hanya p-value. "
             "Memakai rata-rata harian atau periode data yang lebih panjang dapat mengurangi masalah ini.", "warn", key="CATATAN")


# ================================================================== 6. REKOMENDASI
def build_recs(f, d):
    R = []
    pmean, pbad = f["period_mean"], f["period_bad"]
    wp, bp = pmean.idxmax(), pmean.idxmin()
    risk = A.contiguous_windows(f["risk_hours"]) if f["risk_hours"] else f"sekitar pukul {f['peak']['peak_hour']:02d}:00"
    safe = A.contiguous_windows(f["safe_hours"]) if f["safe_hours"] else str(bp)
    R.append(dict(prio="Tinggi" if f["exceed_pct"] > 30 else "Sedang" if f["exceed_pct"] > 10 else "Rendah",
                  title="Atur aktivitas luar ruangan menurut jam", who="Masyarakat, sekolah, kelompok sensitif (anak, lansia, asma/jantung)",
                  when=f"Hindari: {risk} · Utamakan: {safe}",
                  basis=f"{wp}: rata-rata {pmean[wp]:.1f} µg/m³ dan {pbad[wp]:.0f}% jam tidak sehat; {bp}: {pmean[bp]:.1f} µg/m³ dan {pbad[bp]:.0f}% jam tidak sehat.",
                  action="Jadwalkan olahraga dan kegiatan luar ruangan pada jam aman; batasi aktivitas fisik berat pada jam rawan; pakai masker KN95 bila harus keluar; tutup jendela dan gunakan penyaring udara di dalam ruangan pada jam rawan.",
                  limit="Berdasarkan satu stasiun dan satu periode pengamatan; kategori memakai ISPU per jam sebagai pendekatan."))
    ep = f["eps"]
    if len(ep):
        starts = sorted(ep["Mulai"].dt.hour.value_counts().index[:3])
        R.append(dict(prio="Tinggi" if len(ep) >= 3 else "Sedang", title="Terapkan peringatan dini berbasis episode",
                      who="Pengelola lingkungan, pengelola sekolah/fasilitas publik",
                      when="Real-time; episode umumnya dimulai pukul " + ", ".join(f"{h:02d}:00" for h in starts),
                      basis=f"{len(ep)} episode (PM2.5 > 55,4 µg/m³ selama ≥ 3 jam berturut-turut); terpanjang {ep['Durasi (jam)'].max()} jam (mulai {ep.loc[ep['Durasi (jam)'].idxmax(), 'Mulai']:%a %d/%m %H:%M}), puncak {ep['Puncak (µg/m³)'].max():.0f} µg/m³.",
                      action="Gunakan aturan: bila PM2.5 melewati 55,4 µg/m³ selama 3 jam berturut-turut → status WASPADA, sebarkan imbauan masker dan kurangi aktivitas luar ruangan; pantau sampai 2 jam berturut-turut di bawah ambang.",
                      limit="Ambang 55,4 µg/m³ mengikuti batas ISPU Tidak Sehat; panjang episode 3 jam adalah usulan yang dapat disesuaikan."))
    top = max(f["ispu_mean"], key=f["ispu_mean"].get) if f["ispu_mean"] else None
    co = f["corr"].set_index("Variabel")
    if top:
        cot = (f" PM2.5 paling erat berkorelasi dengan CO (r = {co.loc['CO', 'r Pearson']:.2f}), yang mengarah ke sumber pembakaran/kendaraan."
               if "CO" in co.index and co.loc["CO", "r Pearson"] > .3 else "")
        wd = f["day_mean"].idxmax()
        R.append(dict(prio="Tinggi" if f["ispu_mean"][top] > 80 else "Sedang", title=f"Prioritaskan pengendalian {pname(top)}",
                      who="Dinas lingkungan hidup, dinas perhubungan, pengelola kawasan", when=f"Fokus pada {risk}; hari terburuk {wd[1]} {wd[0]:%d/%m}",
                      basis=f"{pname(top)} memiliki sub-indeks ISPU rata-rata {f['ispu_mean'][top]:.0f} (tertinggi).{cot} Rata-rata harian tertinggi {f['day_mean'].max():.1f} µg/m³.",
                      action="Perketat uji emisi dan penertiban kendaraan, awasi pembakaran terbuka, atur lalu lintas pada jam rawan, dan telusuri kegiatan pada hari terburuk untuk mengidentifikasi sumber.",
                      limit="Korelasi bukan sebab-akibat; belum ada data lalu lintas atau inventaris sumber emisi."))
    mr = f["m_raw"]
    if mr and CAL:
        R.append(dict(prio="Sedang", title="Koreksi dan kalibrasi berkala LCS", who="Pengelola jaringan LCS", when="Sebelum data LCS dipakai untuk kategori mutu udara",
                      basis=f"LCS Raw melebihkan PM2.5 rata-rata {mr['Bias']:+.1f} µg/m³ (MAE {CAL['raw_full']['MAE']:.1f}); setelah MLR MAE {CAL['MLR']['full']['MAE']:.2f} (R² {CAL['MLR']['full']['R2']:.2f}), pada uji hold-out {CAL['MLR']['holdout']['MAE']:.2f}.",
                      action=f"Terapkan persamaan koreksi {CAL['MLR']['eq']} untuk pemantauan tren; lakukan kolokasi dengan SPKU secara berkala dan kalibrasi ulang bila bias melebihi ±5 µg/m³; jangan gunakan LCS Raw untuk menentukan kategori resmi.",
                      limit="Model dari ±1 minggu data; perlu divalidasi pada musim dan kondisi kelembapan lain."))
    if abs(f["rh_gap"]) > 10:
        R.append(dict(prio="Sedang", title="Periksa sensor kelembapan", who="Pengelola data dan perawatan alat", when="Segera, sebelum analisis lanjutan",
                      basis=f"Kelembapan LCS rata-rata {d['rh_raw'].mean():.0f}% vs SPKU {d['rh_spku'].mean():.0f}% (selisih {f['rh_gap']:+.0f} poin), terlalu besar untuk sekadar perbedaan kondisi udara.",
                      action="Cek kalibrasi dan penempatan sensor kelembapan pada kedua alat; hingga terverifikasi, gunakan kelembapan LCS (alat yang sama) untuk koreksi PM2.5 LCS dan hindari mencampur RH SPKU.",
                      limit="Dari data ini belum dapat dipastikan alat mana yang keliru."))
    w = f["welch"]
    R.append(dict(prio="Rendah", title="Lanjutkan pemantauan dan perkaya data", who="Pengelola pemantauan dan tim analisis", when="Berkelanjutan",
                  basis=f"Data {len(d)} jam (±{len(d) / 24:.0f} hari); autokorelasi lag-1 {f['ac']['r1']:.2f} sehingga sampel efektif hanya ≈ {f['ac']['neff']:.0f} jam"
                        + (f"; hari kerja vs akhir pekan {'berbeda' if w['p'] < .05 else 'tidak berbeda nyata'} (p = {A.p_fmt(w['p'])})." if w else "."),
                  action="Perpanjang pemantauan minimal 4 minggu dan lintas musim; tambahkan data angin, tinggi lapisan campuran, dan lalu lintas untuk memisahkan pengaruh sumber dan cuaca.",
                  limit="Pola jam/hari dapat berubah pada periode lain."))
    return R


def page_info():
    f = F
    pk, cat = f["peak"], f["cat_mean"]
    unhealthy = f["share"][["Tidak Sehat", "Sangat Tidak Sehat", "Berbahaya"]].sum()
    wp = f["period_mean"].idxmax()
    top = max(f["ispu_mean"], key=f["ispu_mean"].get)
    k = st.columns(3)
    card(k[0], "Kondisi udara", f"{f['pm_mean']:.1f} µg/m³", chip(cat) + f" · {unhealthy:.0f}% jam Tidak Sehat+")
    card(k[1], "Polutan utama", pname(top), f"ISPU rata-rata {f['ispu_mean'][top]:.0f}")
    card(k[2], "Waktu terburuk", str(wp), f"puncak {pk['t_max']:%a %d/%m %H:%M} · {pk['max']:.0f} µg/m³")
    st.write("")
    recs = build_recs(f, df)
    t1, t2, t3, t4 = st.tabs(["✅ Rekomendasi", "🗓 Pola Jam & Hari", "🚨 Peringatan Dini", "❓ Jawaban 6 Pertanyaan"])
    with t1:
        for r in recs:
            c = PRIO[r["prio"]]
            st.markdown(f'<div class="rec" style="border-left-color:{c}"><div class="h"><span class="chip" style="background:{c}">Prioritas {r["prio"]}</span> '
                        f'&nbsp;{loc(r["title"])}</div><div class="m">👥 {loc(r["who"])} &nbsp;·&nbsp; 🕒 {loc(r["when"])}</div>'
                        f'<div><b>Dasar data:</b> {loc(r["basis"])}</div><div><b>Tindakan:</b> {loc(r["action"])}</div>'
                        f'<div class="l">Batasan: {loc(r["limit"])}</div></div>', unsafe_allow_html=True)
        st.download_button("⬇️ Unduh hasil analisis (Excel)", build_report(f, recs), "hasil_analisis_kualitas_udara.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    with t2:
        c1, c2 = st.columns([1.4, 1])
        hm = df.pivot_table(index="day", columns="hour", values="pm25_spku", aggfunc="mean")
        hm = hm.reindex([x for x in D.DAYS_ID.values() if x in hm.index])
        fig = px.imshow(hm, aspect="auto", labels=dict(x="Jam", y="", color="µg/m³"),
                        color_continuous_scale=[[0, "#2E9E5B"], [.35, "#E9C23A"], [.6, "#F28C28"], [1, "#D7263D"]])
        c1.plotly_chart(style(fig, 320, False).update_layout(title="Rata-rata PM2.5 SPKU per hari × jam"), width="stretch")
        rate = f["rate"]
        fig = go.Figure(go.Bar(x=rate.index, y=rate.values, marker_color=np.where(rate.values >= 50, "#D7263D", "#9FB3C8")))
        c2.plotly_chart(style(fig, 320, False).update_layout(title="% hari PM2.5 > 55,4 per jam").update_xaxes(dtick=3, title="Jam"), width="stretch")
        tab_note(f"Jam rawan (≥ 50% hari melewati 55,4 µg/m³): <b>{A.contiguous_windows(f['risk_hours']) if f['risk_hours'] else 'tidak ada'}</b>. "
                 f"Jam relatif aman (≤ 20%): <b>{A.contiguous_windows(f['safe_hours']) if f['safe_hours'] else 'tidak ada'}</b>. "
                 "Warna merah pada heatmap menunjukkan kombinasi hari dan jam dengan kualitas udara terburuk.")
    with t3:
        ep = f["eps"]
        if len(ep):
            k = st.columns(3)
            card(k[0], "Episode terdeteksi", str(len(ep)), "PM2.5 > 55,4 µg/m³ ≥ 3 jam berturut-turut")
            card(k[1], "Episode terpanjang", f"{ep['Durasi (jam)'].max()} jam", "")
            card(k[2], "Puncak tertinggi", f"{ep['Puncak (µg/m³)'].max():.0f} µg/m³", "")
            st.write("")
            show_ep = ep.assign(Mulai=ep["Mulai"].dt.strftime("%a %d/%m %H:%M").map(loc), Selesai=ep["Selesai"].dt.strftime("%a %d/%m %H:%M").map(loc))
            st.dataframe(show_ep, width="stretch", hide_index=True)
            tab_note("Setiap baris adalah kejadian udara tidak sehat yang berlangsung berkelanjutan. Tabel ini dapat dipakai sebagai "
                     "dasar aturan peringatan dini dan untuk menelusuri penyebab pada tanggal/jam tertentu.")
        else:
            note("Tidak ada episode tidak sehat berkelanjutan pada filter ini.", "good")
    with t4:
        co = f["corr"].set_index("Variabel")
        gt = lambda n: co.loc[n, "r Pearson"] if n in co.index else np.nan
        mr, mv = f["m_raw"], f["m_valid"]
        qa = [("Bagaimana kondisi kualitas udara?", f"Rata-rata PM2.5 SPKU {f['pm_mean']:.1f} µg/m³ ({cat}); Baik {f['share']['Baik']:.0f}%, Sedang {f['share']['Sedang']:.0f}%, Tidak Sehat ke atas {unhealthy:.0f}% jam."),
              ("Polutan apa yang paling perlu diperhatikan?", f"{pname(top)} (ISPU rata-rata {f['ispu_mean'][top]:.0f}); polutan lain rata-rata: " + ", ".join(f"{pname(p)} {A.ispu_category(v)[0]}" for p, v in f["ispu_mean"].items() if p != top) + "."),
              ("Kapan kondisi terburuk?", f"Puncak {pk['max']:.1f} µg/m³ pada {pk['t_max']:%A %d %b %H:%M}; periode terburuk {wp} ({f['period_mean'].max():.1f} µg/m³); jam rawan {A.contiguous_windows(f['risk_hours']) if f['risk_hours'] else '-'}."),
              ("Bagaimana hubungan suhu dan kelembapan dengan polutan?", f"Suhu–PM2.5 r = {gt('Suhu SPKU'):.2f}; kelembapan LCS–PM2.5 r = {gt('Kelembapan LCS Raw'):.2f}; angin r = {gt('Kecepatan angin'):.2f}; CO r = {gt('CO'):.2f}. Ini asosiasi, bukan sebab-akibat."),
              ("Seberapa baik LCS dibanding SPKU?", f"Raw: r = {mr['r']:.2f}, MAE {mr['MAE']:.1f}, MAPE {mr['MAPE']:.0f}%. Valid: r = {mv['r']:.2f}, MAE {mv['MAE']:.1f}, MAPE {mv['MAPE']:.0f}%. LCS layak untuk memantau tren, nilai absolutnya perlu dikoreksi."),
              ("Informasi apa yang dapat dipakai untuk bertindak?", "Lihat tab Rekomendasi (tindakan per pihak) dan Peringatan Dini (aturan dan daftar episode).")]
        for q, a in qa:
            with st.expander(q, expanded=False):
                st.markdown(loc(a), unsafe_allow_html=True)


def build_report(f, recs):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame([{"Prioritas": r["prio"], "Rekomendasi": r["title"], "Untuk": r["who"], "Kapan": r["when"], "Dasar data": r["basis"],
                       "Tindakan": r["action"], "Batasan": r["limit"]} for r in recs]).to_excel(xw, sheet_name="Rekomendasi", index=False)
        A.pollutant_summary(df, [c for c in D.POLLUTANTS if c in df]).to_excel(xw, sheet_name="Statistik polutan", index=False)
        pd.DataFrame([{"Perbandingan": n, **(A.agreement(df, a, b) or {})} for n, (a, b) in PAIRS.items()]).to_excel(xw, sheet_name="SPKU vs LCS", index=False)
        f["corr"].to_excel(xw, sheet_name="Korelasi PM2.5", index=False)
        f["eps"].to_excel(xw, sheet_name="Episode tidak sehat", index=False)
        df.groupby("hour")[[c for c in D.POLLUTANTS if c in df]].mean().round(2).rename(columns=label).to_excel(xw, sheet_name="Profil per jam")
        df.drop(columns=["date"]).rename(columns=label).to_excel(xw, sheet_name="Data bersih", index=False)
    return buf.getvalue()


# ================================================================== 7. DATA
def page_data():
    k = st.columns(4)
    card(k[0], "Periode", f"{DF_ALL['time'].min():%d/%m} – {DF_ALL['time'].max():%d/%m/%Y}", f"{DF_ALL['time'].dt.date.nunique()} hari kalender")
    card(k[1], "Observasi", f"{len(DF_ALL)} jam", "resolusi per jam")
    card(k[2], "Duplikat timestamp", "0" if not any("duplikat" in l for l in CLEAN_LOG) else "ada", "lihat log")
    card(k[3], "Variabel numerik", str(len([c for c in D.VARS if c in DF_ALL])), "SPKU + LCS")
    st.write("")
    t1, t2, t3, t4 = st.tabs(["🧹 Struktur & Log", "❓ Variabel & Missing", "📏 Outlier", "🔎 Detail Data"])
    with t1:
        st.dataframe(D.profile_sheets(sheets), width="stretch", hide_index=True)
        st.markdown("\n".join(f"- {l}" for l in CLEAN_LOG))
        st.markdown("- Waktu (WIB) menjadi kunci penggabungan semua sheet; kolom pemisah yang kosong dibuang.\n"
                    "- Outlier hanya ditandai (IQR) dan **tidak dibuang** karena lonjakan polusi adalah informasi penting.\n"
                    "- Imputasi opsional di sidebar: interpolasi waktu untuk celah di tengah, median untuk ujung deret.")
    with t2:
        st.dataframe(D.missing_table(DF_RAW), width="stretch", hide_index=True)
        tab_note("Tabel dihitung dari data sebelum imputasi. Variabel dengan missing 0% siap dianalisis tanpa pengisian.")
    with t3:
        st.dataframe(D.outlier_table(DF_RAW), width="stretch", hide_index=True)
        tab_note("Outlier ditentukan dengan aturan 1,5×IQR. Nilai tinggi pada PM2.5 dan CO umumnya lonjakan nyata (jam sibuk), bukan galat alat.")
    with t4:
        cols = st.multiselect("Kolom", [c for c in D.VARS if c in df], default=["pm25_spku", "pm25_valid", "pm25_raw", "temp_spku", "rh_raw", "co", "no2"], format_func=label)
        view = df[["time", "day"] + cols + ["kategori", "dominant"]].copy()
        view["dominant"] = view["dominant"].map(label)
        out = view.rename(columns={**{c: f"{label(c)} ({unit(c)})" for c in cols}, "time": "Waktu (WIB)", "day": "Hari", "kategori": "Kategori ISPU", "dominant": "Polutan penentu"})
        st.dataframe(out, width="stretch", hide_index=True, height=380)
        c1, c2 = st.columns(2)
        c1.download_button("⬇️ Unduh data terfilter (CSV)", out.to_csv(index=False).encode("utf-8-sig"), "data_kualitas_udara.csv", "text/csv")
        bx = io.BytesIO()
        out.to_excel(bx, index=False)
        c2.download_button("⬇️ Unduh data terfilter (Excel)", bx.getvalue(), "data_kualitas_udara.xlsx")


{"Overview": page_overview, "Analisis Polutan": page_pollutants, "SPKU vs LCS": page_compare, "Pola Lingkungan": page_environment,
 "Analisis Statistik": page_stats, "Informasi & Rekomendasi": page_info, "Data & Kualitas Data": page_data}[page]()

st.sidebar.markdown("---")
st.sidebar.caption(f"Ringkasan: PM2.5 SPKU rata-rata {F['pm_mean']:.1f} µg/m³ ({F['cat_mean']}), {F['exceed_pct']:.0f}% jam > 55,4, "
                   f"puncak rata-rata pukul {F['peak']['peak_hour']:02d}:00.")
