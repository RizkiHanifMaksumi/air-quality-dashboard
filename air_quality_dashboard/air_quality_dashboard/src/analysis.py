"""Metrik, uji statistik, ISPU, dan pembangkit interpretasi/rekomendasi otomatis."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import cohen_kappa_score

from .data_processing import label, unit

ALPHA = 0.05

# ---------------------------------------------------------------- ISPU
# Titik batas ISPU (Permen LHK No. P.14/2020), konsentrasi µg/m³
ISPU_LEVELS = [0, 50, 100, 200, 300, 500]
ISPU_BP = {
    "pm25_spku": [0, 15.5, 55.4, 150.4, 250.4, 500],
    "so2": [0, 52, 180, 400, 800, 1200],
    "co": [0, 4000, 8000, 15000, 30000, 45000],
    "o3": [0, 120, 235, 400, 800, 1000],
    "no2": [0, 80, 200, 1130, 2260, 3000],
}
CATEGORIES = [  # (batas atas ISPU, nama, warna, saran)
    (50, "Baik", "#2E9E5B", "Aman untuk semua aktivitas luar ruangan."),
    (100, "Sedang", "#E9C23A", "Kelompok sensitif sebaiknya membatasi aktivitas berat di luar ruangan."),
    (200, "Tidak Sehat", "#F28C28", "Kurangi aktivitas luar ruangan; gunakan masker bila harus keluar."),
    (300, "Sangat Tidak Sehat", "#D7263D", "Hindari aktivitas luar ruangan; tutup jendela."),
    (10_000, "Berbahaya", "#6B2D5C", "Tetap di dalam ruangan dan ikuti arahan otoritas."),
]
CAT_ORDER = [c[1] for c in CATEGORIES]
CAT_COLORS = {c[1]: c[2] for c in CATEGORIES}


def ispu(value, pollutant):
    if pd.isna(value) or pollutant not in ISPU_BP:
        return np.nan
    return float(np.interp(value, ISPU_BP[pollutant], ISPU_LEVELS))


def ispu_category(i):
    if pd.isna(i):
        return ("Tidak ada data", "#8A94A6", "")
    for hi, name, color, advice in CATEGORIES:
        if i <= hi:
            return (name, color, advice)


def pm25_category(v):
    """Kategori langsung dari konsentrasi PM2.5."""
    return ispu_category(ispu(v, "pm25_spku"))


def add_ispu(df):
    out = df.copy()
    for p in ISPU_BP:
        if p in out:
            out[f"ispu_{p}"] = out[p].apply(lambda v: ispu(v, p))
    cols = [f"ispu_{p}" for p in ISPU_BP if f"ispu_{p}" in out]
    out["ispu_max"] = out[cols].max(axis=1)
    out["dominant"] = out[cols].idxmax(axis=1).str.replace("ispu_", "")
    out["kategori"] = out["ispu_max"].apply(lambda i: ispu_category(i)[0])
    return out


# ---------------------------------------------------------------- metrik akurasi
def agreement(df, ref, test):
    d = df[[ref, test]].dropna()
    if len(d) < 3:
        return None
    e = d[test] - d[ref]
    r, p = stats.pearsonr(d[ref], d[test])
    mape = (np.abs(e) / d[ref]).replace(np.inf, np.nan).mean() * 100 if (d[ref] > 1).all() else np.nan
    slope, intercept = np.polyfit(d[ref], d[test], 1)
    return {"n": len(d), "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "MAPE": mape, "Bias": e.mean(), "r": r, "p": p, "R2": r ** 2,
            "slope": slope, "intercept": intercept}


def agreement_verdict(m, var="PM2.5"):
    if m is None:
        return "Data tidak cukup untuk dibandingkan."
    tr = "sangat kuat" if m["r"] >= .9 else "kuat" if m["r"] >= .7 else "sedang" if m["r"] >= .5 else "lemah"
    arah = "lebih tinggi" if m["Bias"] > 0 else "lebih rendah"
    acc = ("rendah" if m["MAPE"] < 15 else "sedang" if m["MAPE"] < 30 else "besar") if not np.isnan(m["MAPE"]) else None
    s = (f"Korelasi {tr} (r = {m['r']:.2f}): LCS {'mampu' if m['r'] >= .7 else 'kurang mampu'} mengikuti naik-turun {var} SPKU. "
         f"Secara rata-rata LCS membaca {abs(m['Bias']):.2f} {arah} dari SPKU (MAE {m['MAE']:.2f}, RMSE {m['RMSE']:.2f}).")
    if acc:
        s += f" Galat relatif (MAPE {m['MAPE']:.1f}%) tergolong {acc}."
    s += f" Kemiringan garis regresi {m['slope']:.2f} " + (
        "mendekati 1, artinya skala pembacaan sudah sebanding." if abs(m["slope"] - 1) < .15 else
        "menunjukkan LCS melebih-lebihkan perubahan konsentrasi." if m["slope"] > 1 else
        "menunjukkan LCS meredam perubahan konsentrasi.")
    return s


def _reg(y, p):
    e = p - y
    ss = ((y - y.mean()) ** 2).sum()
    return {"R2": 1 - (e ** 2).sum() / ss, "RMSE": float(np.sqrt((e ** 2).mean())),
            "MAE": float(np.abs(e).mean()), "Bias": float(e.mean())}


def calibrate_models(df, ref="pm25_spku", raw="pm25_raw", temp="temp_lcs", rh="rh_raw", split=0.7):
    """SLR: SPKU ~ Raw. MLR: SPKU ~ Raw + Suhu LCS + RH LCS.
    'full' = dilatih & dinilai pada seluruh data (seperti laporan); 'holdout' = latih 70% awal, uji 30% akhir."""
    d = df[["time", ref, raw, temp, rh]].dropna().sort_values("time").reset_index(drop=True)
    if len(d) < 30:
        return None
    k = int(len(d) * split)
    tr, te = d.iloc[:k], d.iloc[k:]
    out = {"data": d, "split_time": te["time"].iloc[0],
           "raw_full": _reg(d[ref], d[raw]), "raw_holdout": _reg(te[ref], te[raw])}
    for name, cols in {"SLR": [raw], "MLR": [raw, temp, rh]}.items():
        m = LinearRegression().fit(d[cols], d[ref])
        mt = LinearRegression().fit(tr[cols], tr[ref])
        c = m.coef_
        eq = f"PM2.5 = {m.intercept_:.2f} + {c[0]:.3f}·Raw" + (
            f" {c[1]:+.3f}·Suhu {c[2]:+.3f}·RH" if len(c) > 1 else "")
        out[name] = {"pred": m.predict(d[cols]), "full": _reg(d[ref], m.predict(d[cols])),
                     "holdout": _reg(te[ref], mt.predict(te[cols])), "eq": eq}
    return out


# ---------------------------------------------------------------- uji statistik
def r_strength(r):
    a = abs(r)
    s = "sangat kuat" if a >= .8 else "kuat" if a >= .6 else "sedang" if a >= .4 else "lemah" if a >= .2 else "sangat lemah"
    return f"{s} {'positif' if r > 0 else 'negatif'}"


def normality(df, cols):
    rows = []
    for c in cols:
        s = df[c].dropna()
        if len(s) < 8:
            continue
        w, p = stats.shapiro(s)
        rows.append({"Variabel": label(c), "n": len(s), "W": round(w, 4), "p-value": p,
                     "Skewness": round(stats.skew(s), 2),
                     "Keputusan": "Tolak H0 → tidak normal" if p < ALPHA else "Gagal tolak H0 → normal"})
    return pd.DataFrame(rows)


def pearson_table(df, target, cols):
    rows = []
    for c in cols:
        d = df[[target, c]].dropna()
        if len(d) < 5 or c == target:
            continue
        r, p = stats.pearsonr(d[target], d[c])
        rho, _ = stats.spearmanr(d[target], d[c])
        rows.append({"Variabel": label(c), "n": len(d), "r Pearson": round(r, 3), "p-value": p,
                     "ρ Spearman": round(rho, 3), "Kekuatan": r_strength(r),
                     "Signifikan": "Ya" if p < ALPHA else "Tidak"})
    return pd.DataFrame(rows).sort_values("r Pearson", key=abs, ascending=False)


def paired_test(df, a, b):
    d = df[[a, b]].dropna()
    diff = d[b] - d[a]
    sw_p = stats.shapiro(diff)[1]
    t, p = stats.ttest_rel(d[b], d[a])
    w, pw = stats.wilcoxon(d[b], d[a])
    dz = diff.mean() / diff.std(ddof=1)
    return {"n": len(d), "mean_diff": diff.mean(), "t": t, "p": p, "W": w, "p_w": pw,
            "shapiro_p": sw_p, "cohen_dz": dz}


def anova_groups(df, value, group, min_n=5):
    d = df[[value, group]].dropna()
    groups = {str(k): g[value].values for k, g in d.groupby(group, observed=True) if len(g) >= min_n}
    if len(groups) < 2:
        return None
    vals = list(groups.values())
    f, p = stats.f_oneway(*vals)
    lev_p = stats.levene(*vals)[1]
    h, pk = stats.kruskal(*vals)
    norm_ok = all(stats.shapiro(v)[1] >= ALPHA for v in vals if len(v) >= 8)
    grand = d[value].mean()
    ss_b = sum(len(v) * (v.mean() - grand) ** 2 for v in vals)
    eta2 = ss_b / ((d[value] - grand) ** 2).sum()
    tukey = None
    if p < ALPHA:
        res = stats.tukey_hsd(*vals)
        names = list(groups)
        tukey = pd.DataFrame([{"Kelompok A": names[i], "Kelompok B": names[j],
                               "Selisih rata-rata": round(vals[i].mean() - vals[j].mean(), 2),
                               "p-value": res.pvalue[i, j],
                               "Berbeda?": "Ya" if res.pvalue[i, j] < ALPHA else "Tidak"}
                              for i in range(len(names)) for j in range(i + 1, len(names))])
    summary = pd.DataFrame({"Kelompok": list(groups), "n": [len(v) for v in vals],
                            "Rata-rata": [round(v.mean(), 2) for v in vals],
                            "Simpangan baku": [round(v.std(ddof=1), 2) for v in vals]})
    return {"F": f, "p": p, "levene_p": lev_p, "H": h, "p_kw": pk, "normal": norm_ok,
            "eta2": eta2, "tukey": tukey, "summary": summary}


def chi_square(df, a, b):
    ct = pd.crosstab(df[a], df[b])
    ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return None
    chi2, p, dof, exp = stats.chi2_contingency(ct)
    low = (exp < 5).mean() * 100
    n = ct.values.sum()
    v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    res = {"table": ct, "chi2": chi2, "p": p, "dof": dof, "expected": pd.DataFrame(exp, ct.index, ct.columns),
           "low_pct": low, "valid": low <= 20 and (exp >= 1).all(), "cramer_v": v}
    if ct.shape == (2, 2) and not res["valid"]:
        res["fisher_p"] = stats.fisher_exact(ct.values)[1]
    return res


def mcnemar(df, a, b):
    """McNemar eksak untuk dua klasifikasi biner berpasangan."""
    d = df[[a, b]].dropna()
    b_ = int(((d[a] == 0) & (d[b] == 1)).sum())
    c_ = int(((d[a] == 1) & (d[b] == 0)).sum())
    p = stats.binomtest(min(b_, c_), b_ + c_, .5).pvalue if b_ + c_ else 1.0
    kappa = cohen_kappa_score(d[a], d[b])
    return {"b": b_, "c": c_, "p": p, "kappa": kappa, "agree": (d[a] == d[b]).mean() * 100}


def p_fmt(p):
    return "< 0,001" if p < .001 else f"{p:.4f}".replace(".", ",")


def decision(p):
    return "Tolak H0" if p < ALPHA else "Gagal tolak H0"


# ---------------------------------------------------------------- pola waktu
def hourly_profile(df, col):
    return df.groupby("hour")[col].agg(["mean", "median", "max", "count"]).reset_index()


def peak_info(df, col):
    s = df.set_index("time")[col].dropna()
    if s.empty:
        return None
    prof = df.groupby("hour")[col].mean()
    daily = df.groupby("date")[col].mean()
    return {"max": s.max(), "t_max": s.idxmax(), "min": s.min(), "t_min": s.idxmin(),
            "peak_hour": int(prof.idxmax()), "low_hour": int(prof.idxmin()),
            "peak_hour_val": prof.max(), "low_hour_val": prof.min(),
            "worst_day": daily.idxmax(), "worst_day_val": daily.max(),
            "best_day": daily.idxmin(), "best_day_val": daily.min()}


def high_hours(df, col="pm25_spku", thr=55.4):
    """Jam-jam yang paling sering melewati ambang."""
    d = df.dropna(subset=[col])
    rate = d.assign(ex=d[col] > thr).groupby("hour")["ex"].mean() * 100
    return rate


def contiguous_windows(hours):
    """[0,1,2,7,8] -> '00–02, 07–08'"""
    hours = sorted(hours)
    if not hours:
        return "-"
    out, start, prev = [], hours[0], hours[0]
    for h in hours[1:] + [None]:
        if h is None or h != prev + 1:
            out.append(f"{start:02d}:00" if start == prev else f"{start:02d}:00–{prev:02d}:59")
            if h is not None:
                start = h
        if h is not None:
            prev = h
    return ", ".join(out)


def pollutant_summary(df, cols):
    rows = []
    for c in cols:
        if c not in df or df[c].notna().sum() == 0:
            continue
        s = df.set_index("time")[c].dropna()
        pk = peak_info(df, c)
        row = {"Parameter": label(c), "Satuan": unit(c), "Rata-rata": round(s.mean(), 2),
               "Median": round(s.median(), 2), "Min": round(s.min(), 2), "Maks": round(s.max(), 2),
               "Waktu maks": f"{pk['t_max']:%a %d/%m %H:%M}", "Jam puncak rata-rata": f"{pk['peak_hour']:02d}:00",
               "CV (%)": round(s.std() / s.mean() * 100, 1)}
        if c in ISPU_BP:
            row["ISPU rata-rata"] = round(df[c].apply(lambda v: ispu(v, c)).mean(), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def welch_test(df, value, group, ga, gb):
    x = df.loc[df[group] == ga, value].dropna()
    y = df.loc[df[group] == gb, value].dropna()
    if len(x) < 5 or len(y) < 5:
        return None
    t, p = stats.ttest_ind(x, y, equal_var=False)
    u, pu = stats.mannwhitneyu(x, y)
    sp = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return {"nx": len(x), "ny": len(y), "mx": x.mean(), "my": y.mean(), "t": t, "p": p,
            "U": u, "p_u": pu, "d": (x.mean() - y.mean()) / sp}


def autocorr(df, col):
    s = df.set_index("time")[col].dropna()
    r1 = s.autocorr(1)
    return {"n": len(s), "r1": r1, "neff": len(s) * (1 - r1) / (1 + r1)}


def episodes(df, col="pm25_spku", thr=55.4, min_len=3):
    """Episode = PM2.5 di atas ambang selama >= min_len jam berturut-turut (jam kosong memutus episode)."""
    d = df[["time", col]].reset_index(drop=True)
    above = d[col] > thr
    grp = (above != above.shift()).cumsum()
    rows = []
    for _, g in d.groupby(grp):
        if above[g.index[0]] and len(g) >= min_len:
            rows.append({"Mulai": g["time"].iloc[0], "Selesai": g["time"].iloc[-1],
                         "Durasi (jam)": len(g), "Puncak (µg/m³)": round(g[col].max(), 1)})
    return pd.DataFrame(rows)
