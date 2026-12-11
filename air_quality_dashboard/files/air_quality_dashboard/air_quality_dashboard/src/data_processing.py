"""Pembacaan, pemeriksaan kualitas, dan pembersihan data SPKU + LCS."""
import re
import numpy as np
import pandas as pd

# Nama kolom standar -> (label tampilan, satuan, sumber)
VARS = {
    "pm25_spku":   ("PM2.5 SPKU", "µg/m³", "SPKU"),
    "pm25_valid":  ("PM2.5 LCS Valid", "µg/m³", "LCS"),
    "pm25_raw":    ("PM2.5 LCS Raw", "µg/m³", "LCS"),
    "temp_spku":   ("Suhu SPKU", "°C", "SPKU"),
    "temp_lcs":    ("Suhu LCS Raw", "°C", "LCS"),
    "rh_spku":     ("Kelembapan SPKU", "%", "SPKU"),
    "rh_valid":    ("Kelembapan LCS Valid", "%", "LCS"),
    "rh_raw":      ("Kelembapan LCS Raw", "%", "LCS"),
    "so2":         ("SO2", "µg/m³", "SPKU"),
    "no2":         ("NO2", "µg/m³", "SPKU"),
    "co":          ("CO", "µg/m³", "SPKU"),
    "o3":          ("O3", "µg/m³", "SPKU"),
    "wind":        ("Kecepatan angin", "m/s", "SPKU"),
    "co2":         ("CO2 LCS Raw", "ppm", "LCS"),
}
POLLUTANTS = ["pm25_spku", "co", "so2", "no2", "o3", "co2"]

# Rentang fisik wajar (bukan ambang mutu) untuk mendeteksi bacaan mustahil
PHYS_RANGE = {
    "pm25_spku": (0, 1000), "pm25_valid": (0, 1000), "pm25_raw": (0, 1000),
    "temp_spku": (15, 45), "temp_lcs": (15, 50),
    "rh_spku": (5, 100), "rh_valid": (5, 100), "rh_raw": (5, 100),
    "so2": (0, 2000), "no2": (0, 3000), "co": (0, 60000), "o3": (0, 1500),
    "wind": (0, 40), "co2": (300, 5000),
}

# Pencocokan header Excel -> nama standar (case-insensitive, regex)
PATTERNS = [
    (r"waktu", "time"),
    (r"pm2\.5.*dki", "pm25_spku"), (r"pm2\.5.*lcs valid", "pm25_valid"), (r"pm2\.5.*lcs raw", "pm25_raw"),
    (r"suhu.*dki", "temp_spku"), (r"suhu.*lcs", "temp_lcs"),
    (r"kelembapan.*dki", "rh_spku"), (r"kelembapan.*lcs valid", "rh_valid"), (r"kelembapan.*lcs raw", "rh_raw"),
    (r"so2", "so2"), (r"no2", "no2"), (r"\bco\b \(", "co"), (r"o3", "o3"),
    (r"angin", "wind"), (r"co2", "co2"),
]

DAYS_ID = {0: "Senin", 1: "Selasa", 2: "Rabu", 3: "Kamis", 4: "Jumat", 5: "Sabtu", 6: "Minggu"}


def label(col):
    return VARS.get(col, (col, "", ""))[0]


def unit(col):
    return VARS.get(col, ("", "", ""))[1]


def _rename(df):
    mapping = {}
    for c in df.columns:
        lc = str(c).lower()
        for pat, std in PATTERNS:
            if re.search(pat, lc) and std not in mapping.values():
                mapping[c] = std
                break
    return df.rename(columns=mapping)[list(mapping.values())]


def load_raw(source):
    """Membaca semua sheet. `source` = path atau file-like (upload)."""
    sheets = pd.read_excel(source, sheet_name=None)
    return {name: df for name, df in sheets.items()}


def profile_sheets(sheets):
    """Ringkasan per sheet: dimensi, kolom kosong total, missing per kolom."""
    rows = []
    for name, df in sheets.items():
        empty = [c for c in df.columns if df[c].isna().all()]
        rows.append({
            "Sheet": name, "Baris": len(df), "Kolom": df.shape[1],
            "Kolom kosong total": len(empty),
            "Kolom berisi data": ", ".join(str(c) for c in df.columns if c not in empty),
        })
    return pd.DataFrame(rows)


def build_dataset(sheets):
    """Gabungkan seluruh sheet berdasarkan waktu dan kembalikan (df, log)."""
    log = []
    frames = {}
    for name, df in sheets.items():
        d = _rename(df.dropna(axis=1, how="all"))
        if "time" not in d:
            log.append(f"Sheet '{name}' dilewati: tidak ada kolom waktu.")
            continue
        d["time"] = pd.to_datetime(d["time"], errors="coerce")
        bad = d["time"].isna().sum()
        if bad:
            log.append(f"Sheet '{name}': {bad} timestamp tidak terbaca dibuang.")
        d = d.dropna(subset=["time"])
        dup = d.duplicated("time").sum()
        if dup:
            log.append(f"Sheet '{name}': {dup} timestamp duplikat, diambil rata-ratanya.")
            d = d.groupby("time", as_index=False).mean(numeric_only=True)
        d["time"] = d["time"].dt.floor("h")  # sinkronisasi ke jam penuh
        frames[name] = d.set_index("time").sort_index()

    # Sheet referensi gabungan jadi basis; sheet lain menambah kolom yang belum ada
    names = sorted(frames, key=lambda n: -frames[n].shape[1])
    base = frames[names[0]].copy()
    for n in names[1:]:
        other = frames[n]
        shared = [c for c in other.columns if c in base.columns]
        for c in shared:
            j = base[[c]].join(other[[c]], rsuffix="_o", how="inner").dropna()
            diff = (j[c] - j[c + "_o"]).abs().max() if len(j) else 0
            log.append(f"Konsistensi '{label(c)}' sheet '{names[0]}' vs '{n}': "
                       + ("identik." if diff < 1e-6 else f"selisih maks {diff:.2f}."))
        new = [c for c in other.columns if c not in base.columns]
        if new:
            base = base.join(other[new], how="outer")
            log.append(f"Dari sheet '{n}' ditambahkan: {', '.join(label(c) for c in new)}.")

    # Konsistensi timestamp: reindex ke deret jam lengkap
    full = pd.date_range(base.index.min(), base.index.max(), freq="h")
    gaps = len(full) - len(base)
    log.append(f"Timestamp: {len(base)} jam tercatat, {gaps} jam hilang pada rentang "
               f"{full[0]:%d %b %Y %H:%M} – {full[-1]:%d %b %Y %H:%M}.")
    df = base.reindex(full)
    df.index.name = "time"

    # Bacaan di luar rentang fisik -> NaN (dicatat)
    for c, (lo, hi) in PHYS_RANGE.items():
        if c in df:
            m = (df[c] < lo) | (df[c] > hi)
            if m.sum():
                log.append(f"{label(c)}: {m.sum()} nilai di luar rentang fisik [{lo}, {hi}] dijadikan kosong.")
                df.loc[m, c] = np.nan

    if {"rh_valid", "rh_raw"} <= set(df) and np.allclose(df["rh_valid"], df["rh_raw"], equal_nan=True):
        log.append("Kelembapan LCS Valid identik dengan Raw (tidak ada koreksi pada kelembapan).")

    df = add_time_features(df.reset_index())
    return df, log


def add_time_features(df):
    df["date"] = df["time"].dt.date
    df["hour"] = df["time"].dt.hour
    df["day"] = df["time"].dt.dayofweek.map(DAYS_ID)
    df["day_type"] = np.where(df["time"].dt.dayofweek >= 5, "Akhir pekan", "Hari kerja")
    df["period"] = pd.cut(df["hour"], [-1, 5, 11, 17, 23],
                          labels=["Dini hari (00–05)", "Pagi (06–11)", "Siang (12–17)", "Malam (18–23)"])
    return df


def missing_table(df):
    cols = [c for c in VARS if c in df]
    return pd.DataFrame({
        "Variabel": [label(c) for c in cols],
        "Satuan": [unit(c) for c in cols],
        "Sumber": [VARS[c][2] for c in cols],
        "Jumlah data": [int(df[c].notna().sum()) for c in cols],
        "Missing": [int(df[c].isna().sum()) for c in cols],
        "Missing (%)": [round(df[c].isna().mean() * 100, 1) for c in cols],
    })


def outlier_table(df):
    """Deteksi outlier metode IQR (1,5×IQR). Hanya ditandai, tidak dibuang."""
    rows = []
    for c in [c for c in VARS if c in df]:
        s = df[c].dropna()
        q1, q3 = s.quantile([.25, .75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n = int(((s < lo) | (s > hi)).sum())
        rows.append({"Variabel": label(c), "Batas bawah": round(lo, 2), "Batas atas": round(hi, 2),
                     "Jumlah outlier": n, "Persentase (%)": round(n / max(len(s), 1) * 100, 1)})
    return pd.DataFrame(rows)


def outlier_mask(s):
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    return (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)


def impute(df):
    """Imputasi sesuai laporan: interpolasi linear berbasis waktu untuk celah di tengah deret,
    median untuk bagian kosong di ujung deret. Mengembalikan (df, jumlah sel terisi per variabel)."""
    idx = df.set_index("time").copy()
    filled = {}
    for c in [c for c in VARS if c in idx]:
        n = int(idx[c].isna().sum())
        if n:
            s = idx[c].interpolate(method="time", limit_area="inside")
            idx[c] = s.fillna(s.median())
            filled[c] = n
    return idx.reset_index(), filled
