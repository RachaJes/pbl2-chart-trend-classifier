"""
01_generate_dataset.py
=======================
สร้าง Dataset ภาพกราฟแท่งเทียน (Daily / 1D) 5 คลาส สำหรับโปรเจกต์ PBL2 Image Classification

ขั้นตอน
1) โหลดราคาย้อนหลังรายวัน (OHLC) หลายสินทรัพย์
   - --source yfinance : ดึงจาก Yahoo Finance (หุ้น, ETF, ทองคำ, คริปโต, ค่าเงิน, ดัชนี)
   - --source offline  : ใช้ไฟล์ CSV ใน data/raw/ (ข้อมูลจริงจาก Yahoo Finance ที่เผยแพร่ใน repo สาธารณะบน GitHub)
   - --source auto     : ลอง yfinance ก่อน ถ้าใช้ไม่ได้จะใช้ offline (ค่าเริ่มต้น)
2) ตัดเป็น Sliding Window (ค่าเริ่มต้น 50 แท่ง, stride 3 แท่ง)
3) คำนวณคุณลักษณะเชิงปริมาณของแต่ละหน้าต่าง แล้วติดป้ายแบบ Deterministic
     S  = (ความชัน Linear Regression ของราคาปิด x (N-1)) / ATR เฉลี่ยในหน้าต่าง
          -> "ราคาเคลื่อนไปตามเส้นแนวโน้มกี่เท่าของความผันผวนต่อวัน" (ไม่ขึ้นกับระดับราคา)
     R2 = สัมประสิทธิ์การตัดสินใจของเส้นถดถอย (ความต่อเนื่องของทิศทาง)
   กฎ (มี Buffer Zone ระหว่างคลาสเพื่อลด Label Noise บริเวณรอยต่อ):
     Uptrend       :  S >=  T_TREND  และ R2 >= R2_TREND
     Sideway_Up    :  T_SLO <= S <= T_SHI
     Sideway       : |S| <= T_FLAT   และ R2 <= R2_FLAT และ Range/ATR <= RANGE_FLAT (กรอบแคบ)
     Sideway_Down  : -T_SHI <= S <= -T_SLO
     Downtrend     :  S <= -T_TREND  และ R2 >= R2_TREND
     อื่น ๆ (อยู่ใน Buffer Zone) -> ตัดทิ้ง ไม่ใช้ในการเทรน
4) แบ่ง Train/Val/Test = 70/15/15 ตาม "ช่วงเวลา" ของแต่ละสินทรัพย์ (Chronological + Purge)
   หน้าต่างที่คร่อมรอยต่อระหว่างช่วงจะถูกตัดทิ้ง เพื่อไม่ให้แท่งเทียนชุดเดียวกันอยู่ทั้งใน Train และ Test (กัน Data Leakage)
5) สุ่มเลือกให้แต่ละคลาสมีจำนวนเท่ากัน (Balanced) แล้ววาดภาพ 224x224 ที่ไม่มีแกน/ตัวหนังสือ/อินดิเคเตอร์
6) บันทึก metadata.csv + กราฟสรุป Dataset ลง outputs/ + ภาพตัวอย่างสำหรับเว็บแอปลง samples/

ตัวอย่างการรัน
    python src/01_generate_dataset.py                       # auto
    python src/01_generate_dataset.py --source offline --per-class 400
"""
from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Uptrend", "Sideway_Up", "Sideway", "Sideway_Down", "Downtrend"]
SPLIT_RATIO = {"train": 0.70, "val": 0.15, "test": 0.15}

# ---------------- เกณฑ์การติดป้าย (อธิบายใน REPORT_SUMMARY.md) ----------------
T_TREND = 5.0     # |S| ขั้นต่ำของเทรนด์ชัดเจน
R2_TREND = 0.65   # ความต่อเนื่องของเทรนด์ชัดเจน (R² ขั้นต่ำ)
T_SHI = 3.0       # ขอบบนของ Sideway เอียง (Buffer 3.0–5.0 ถูกตัดทิ้ง)
T_SLO = 1.5       # ขอบล่างของ Sideway เอียง
T_FLAT = 0.75     # |S| สูงสุดของ Sideway แนวนอน
R2_FLAT = 0.25    # Sideway แนวนอนต้องไม่มีทิศทางชัด
RANGE_FLAT = 8.0  # Sideway ต้องแกว่งในกรอบแคบ: (High สูงสุด - Low ต่ำสุด) / ATR <= 8

# ---------------- รายการสินทรัพย์สำหรับ yfinance ----------------
YF_TICKERS = {
    # หุ้นสหรัฐฯ
    "AAPL": "US Stock", "MSFT": "US Stock", "NVDA": "US Stock", "AMZN": "US Stock",
    "JPM": "US Stock", "XOM": "US Stock", "KO": "US Stock", "TSLA": "US Stock",
    # ETF / ดัชนี
    "SPY": "ETF", "QQQ": "ETF", "IWM": "ETF", "TLT": "ETF", "GLD": "ETF (Gold)", "^VIX": "Index",
    # สินค้าโภคภัณฑ์
    "GC=F": "Gold Futures", "CL=F": "Oil Futures",
    # คริปโต
    "BTC-USD": "Crypto", "ETH-USD": "Crypto",
    # ค่าเงิน
    "EURUSD=X": "FX", "JPY=X": "FX", "GBPUSD=X": "FX",
}

# ---------------- ไฟล์ offline ใน data/raw (ที่มา ระบุใน README) ----------------
OFFLINE_FILES = {
    "AAPL": ("yahoofinance-AAPL-20040819-20180120.csv", "US Stock"),
    "GOOG": ("yahoofinance-GOOG-20040819-20180120.csv", "US Stock"),
    "INTC": ("yahoofinance-INTC-19950101-20040412.csv", "US Stock"),
    "NVDA": ("nvda-1999-2014.txt", "US Stock"),
    "ORCL": ("orcl-1995-2014.txt", "US Stock"),
    "YHOO": ("yhoo-1996-2015.txt", "US Stock"),
    "SPY": ("yahoofinance-SPY-20080101-20180101.csv", "ETF"),
    "VIX": ("vix-daily.csv", "Index"),
    "BTCUSD": ("btc-hourly.csv", "Crypto"),
    "EURUSD": ("eurusd-hourly.csv", "FX"),
    "JPYUSD": ("jpyusd_barchartdotcom.csv", "FX"),
}


# =============================================================================
# 1) Data loading
# =============================================================================
def _standardize(df: pd.DataFrame) -> pd.DataFrame:
    """แปลงคอลัมน์ให้เป็น Open/High/Low/Close และ index เป็น DatetimeIndex รายวัน"""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}
    rename = {}
    for k in ["open", "high", "low", "close"]:
        if k in lower:
            rename[lower[k]] = k.capitalize()
    if "Close" not in rename.values() and "last" in lower:
        rename[lower["last"]] = "Close"
    df = df.rename(columns=rename)[["Open", "High", "Low", "Close"]]
    df = df.apply(pd.to_numeric, errors="coerce").dropna()
    df = df[(df["High"] >= df["Low"]) & (df["Close"] > 0)]
    # ตัดแท่งที่ O=H=L=C (ข้อมูลยุคเก่าที่มีแค่ราคาปิด) ออก
    df = df[df["High"] > df["Low"]]
    df = df[~df.index.duplicated()].sort_index()
    return df


def _resample_daily(df: pd.DataFrame) -> pd.DataFrame:
    """รวมแท่งรายชั่วโมงเป็นรายวัน (1D)"""
    out = df.resample("1D").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    return out.dropna()


def load_offline(raw_dir: Path) -> dict[str, tuple[pd.DataFrame, str]]:
    data = {}
    for name, (fname, atype) in OFFLINE_FILES.items():
        path = raw_dir / fname
        if not path.exists():
            print(f"  [skip] {path} not found")
            continue
        df = pd.read_csv(path)
        first = df.columns[0]
        if name == "BTCUSD":
            df.index = pd.to_datetime(df["Timestamp"], unit="s")
            df = _resample_daily(_standardize(df))
        elif name == "EURUSD":
            df.index = pd.to_datetime(df[first])
            df = _resample_daily(_standardize(df))
        else:
            df.index = pd.to_datetime(df[first], format="mixed")
        df = _standardize(df)
        data[name] = (df, atype)
    return data


def load_yfinance(start: str, end: str) -> dict[str, tuple[pd.DataFrame, str]]:
    import yfinance as yf  # import ภายในฟังก์ชัน เผื่อเครื่องที่ไม่ได้ติดตั้ง

    data = {}
    for tk, atype in YF_TICKERS.items():
        try:
            df = yf.download(tk, start=start, end=end, interval="1d",
                             auto_adjust=True, progress=False, threads=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = _standardize(df)
            if len(df) > 300:
                data[tk.replace("^", "").replace("=", "_")] = (df, atype)
                print(f"  [yfinance] {tk:10s} {len(df):5d} bars")
        except Exception as e:  # noqa: BLE001
            print(f"  [yfinance] {tk} failed: {e}")
    return data


# =============================================================================
# 2) Features & deterministic labeling
# =============================================================================
def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"],
                    (df["High"] - prev_close).abs(),
                    (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=1).mean()


def window_features(win: pd.DataFrame, atr_win: np.ndarray) -> dict:
    y = win["Close"].to_numpy()
    n = len(y)
    x = np.arange(n)
    slope, intercept = np.polyfit(x, y, 1)
    fit = slope * x + intercept
    ss_res = float(((y - fit) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum()) + 1e-12
    r2 = 1 - ss_res / ss_tot
    mean_atr = float(np.mean(atr_win)) + 1e-12
    s_norm = slope * (n - 1) / mean_atr
    range_atr = (win["High"].max() - win["Low"].min()) / mean_atr
    sma = win["Close"].rolling(20, min_periods=1).mean().to_numpy()
    above_sma = float((y > sma).mean())
    return {
        "slope_price_per_bar": slope,
        "slope_norm_atr": s_norm,
        "slope_pct_per_bar": slope / y.mean() * 100,
        "r2": r2,
        "range_atr": range_atr,
        "pct_change": (y[-1] / y[0] - 1) * 100,
        "frac_above_sma20": above_sma,
    }


def label_rule(s: float, r2: float, range_atr: float) -> str | None:
    if s >= T_TREND and r2 >= R2_TREND:
        return "Uptrend"
    if s <= -T_TREND and r2 >= R2_TREND:
        return "Downtrend"
    if T_SLO <= s <= T_SHI:
        return "Sideway_Up"
    if -T_SHI <= s <= -T_SLO:
        return "Sideway_Down"
    if abs(s) <= T_FLAT and r2 <= R2_FLAT and range_atr <= RANGE_FLAT:
        return "Sideway"
    return None  # Buffer zone -> ambiguous


# =============================================================================
# 3) Windows + chronological split
# =============================================================================
def build_windows(data, window: int, stride: int) -> pd.DataFrame:
    rows = []
    for asset, (df, atype) in data.items():
        a = atr(df).to_numpy()
        n = len(df)
        if n < window * 4:
            continue
        # ขอบเขตเวลา 70/15/15 ของสินทรัพย์นี้ (ตามจำนวนแท่ง)
        b1 = int(n * SPLIT_RATIO["train"])
        b2 = int(n * (SPLIT_RATIO["train"] + SPLIT_RATIO["val"]))
        for st in range(14, n - window + 1, stride):  # เริ่มหลังแท่งที่ 14 เพื่อให้ ATR สมบูรณ์
            en = st + window  # exclusive
            if en <= b1:
                split = "train"
            elif st >= b1 and en <= b2:
                split = "val"
            elif st >= b2:
                split = "test"
            else:
                continue  # Purge: หน้าต่างที่คร่อมรอยต่อ
            win = df.iloc[st:en]
            f = window_features(win, a[st:en])
            lab = label_rule(f["slope_norm_atr"], f["r2"], f["range_atr"])
            rows.append({
                "asset": asset, "asset_type": atype,
                "start_date": win.index[0].date().isoformat(),
                "end_date": win.index[-1].date().isoformat(),
                "start_idx": st, "n_bars": window, "split": split,
                **f, "label": lab,
            })
    return pd.DataFrame(rows)


def balance(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """เลือกตัวอย่างให้แต่ละคลาสเท่ากันในทุก split
    - ลดการซ้อนทับ: ภายใน asset+split เดียวกัน เลือกหน้าต่างที่ start ห่างกันอย่างน้อย min_gap แท่งก่อน
    - กระจายสินทรัพย์: สุ่มแบบ round-robin ข้ามสินทรัพย์"""
    rng = np.random.default_rng(seed)
    chosen = []
    for split, ratio in SPLIT_RATIO.items():
        target = int(round(per_class * ratio))
        for c in CLASSES:
            pool = df[(df["split"] == split) & (df["label"] == c)]
            groups = {a: g.sample(frac=1, random_state=int(rng.integers(1e9)))
                      for a, g in pool.groupby("asset")}
            picked, taken_starts = [], {a: [] for a in groups}
            # สองรอบ: รอบแรกบังคับระยะห่าง 10 แท่ง, รอบสองผ่อนเหลือ 3 แท่ง (=stride) ถ้ายังไม่ครบ
            for min_gap in (10, 0):
                iters = {a: iter(g.itertuples()) for a, g in groups.items()}
                active = list(iters)
                while len(picked) < target and active:
                    for a in list(active):
                        row = next(iters[a], None)
                        if row is None:
                            active.remove(a)
                            continue
                        if row.Index in {p.Index for p in picked}:
                            continue
                        if all(abs(row.start_idx - s) >= min_gap for s in taken_starts[a]):
                            picked.append(row)
                            taken_starts[a].append(row.start_idx)
                            if len(picked) >= target:
                                break
                if len(picked) >= target:
                    break
            if len(picked) < target:
                print(f"  [warn] {split}/{c}: only {len(picked)}/{target} available")
            chosen.extend([p.Index for p in picked])
    return df.loc[chosen].reset_index(drop=True)


# =============================================================================
# 4) Rendering
# =============================================================================
@dataclass
class Style:
    up: str = "#26a69a"
    down: str = "#ef5350"
    bg: str = "white"


def render_candles(win: pd.DataFrame, path: Path, size: int = 224, style: Style = Style()):
    """วาดกราฟแท่งเทียนแบบสะอาด: ไม่มีแกน ตัวหนังสือ กริด หรืออินดิเคเตอร์"""
    o, h, l, c = (win[k].to_numpy() for k in ["Open", "High", "Low", "Close"])
    n = len(win)
    x = np.arange(n)
    colors = np.where(c >= o, style.up, style.down)
    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(style.bg)
    fig.patch.set_facecolor(style.bg)
    # ไส้เทียน
    ax.add_collection(LineCollection([[(xi, li), (xi, hi)] for xi, li, hi in zip(x, l, h)],
                                     colors=colors, linewidths=0.8))
    # ตัวเทียน
    w = 0.35
    span = h.max() - l.min()
    min_body = span * 0.003
    polys = []
    for xi, oi, ci in zip(x, o, c):
        lo_, hi_ = min(oi, ci), max(oi, ci)
        if hi_ - lo_ < min_body:
            hi_ = lo_ + min_body
        polys.append([(xi - w, lo_), (xi + w, lo_), (xi + w, hi_), (xi - w, hi_)])
    ax.add_collection(PolyCollection(polys, facecolors=colors, edgecolors=colors, linewidths=0.4))
    pad = span * 0.05
    ax.set_xlim(-1, n)
    ax.set_ylim(l.min() - pad, h.max() + pad)
    ax.axis("off")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, facecolor=style.bg)
    plt.close(fig)


# =============================================================================
# 5) Summary figures
# =============================================================================
def save_summary(meta: pd.DataFrame, all_windows: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    # จำนวนภาพต่อคลาส x split
    tab = meta.pivot_table(index="label", columns="split", values="asset", aggfunc="count") \
        .reindex(CLASSES)[["train", "val", "test"]]
    tab["total"] = tab.sum(axis=1)
    tab.loc["Total"] = tab.sum()
    tab.to_csv(out_dir / "dataset_class_distribution.csv")
    # สินทรัพย์ x คลาส
    meta.pivot_table(index="asset", columns="label", values="split", aggfunc="count") \
        .reindex(columns=CLASSES).fillna(0).astype(int).to_csv(out_dir / "dataset_asset_distribution.csv")

    fig, ax = plt.subplots(figsize=(8, 4))
    tab.drop(index="Total")[["train", "val", "test"]].plot(kind="bar", stacked=True, ax=ax,
                                                           color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_title("Images per class (stacked by split)")
    ax.set_ylabel("images")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(out_dir / "dataset_class_distribution.png", dpi=150)
    plt.close(fig)

    # Scatter ของกฎ: S vs R2 (ทุกหน้าต่าง) พร้อมเส้นเกณฑ์
    fig, ax = plt.subplots(figsize=(8, 5))
    pal = dict(zip(CLASSES, ["#1a9850", "#91cf60", "#999999", "#fc8d59", "#d73027"]))
    sub = all_windows.sample(min(len(all_windows), 8000), random_state=0)
    amb = sub[sub["label"].isna()]
    ax.scatter(amb["slope_norm_atr"], amb["r2"], s=3, c="#dddddd", label="ambiguous (dropped)")
    for c in CLASSES:
        d = sub[sub["label"] == c]
        ax.scatter(d["slope_norm_atr"], d["r2"], s=3, c=pal[c], label=c)
    for v in [T_TREND, -T_TREND, T_SHI, -T_SHI, T_SLO, -T_SLO, T_FLAT, -T_FLAT]:
        ax.axvline(v, color="k", lw=0.5, ls="--")
    ax.axhline(R2_TREND, color="k", lw=0.5, ls=":")
    ax.set_xlim(-15, 15)
    ax.set_xlabel("S = regression slope x (N-1) / ATR")
    ax.set_ylabel("R²")
    ax.set_title("Deterministic labeling rules on all sliding windows")
    ax.legend(markerscale=4, fontsize=8, loc="lower center", ncol=3)
    fig.tight_layout()
    fig.savefig(out_dir / "labeling_rule_scatter.png", dpi=150)
    plt.close(fig)

    # ภาพตัวอย่าง 4 ภาพต่อคลาส
    from PIL import Image
    fig, axes = plt.subplots(len(CLASSES), 4, figsize=(8, 10))
    for i, c in enumerate(CLASSES):
        rows = meta[(meta["label"] == c) & (meta["split"] == "train")].sample(4, random_state=1)
        for j, (_, r) in enumerate(rows.iterrows()):
            axes[i, j].imshow(Image.open(ROOT / r["filepath"]))
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            axes[i, j].set_xlabel(f"{r['asset']} S={r['slope_norm_atr']:.1f} R²={r['r2']:.2f}", fontsize=7)
        axes[i, 0].set_ylabel(c, fontsize=10)
    fig.suptitle("Sample training images per class")
    fig.tight_layout()
    fig.savefig(out_dir / "dataset_samples_grid.png", dpi=150)
    plt.close(fig)


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["auto", "yfinance", "offline"], default="auto")
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--per-class", type=int, default=400)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "data"))
    args = ap.parse_args()

    out = Path(args.out)
    print(f"[1/5] Loading data (source={args.source})")
    data = {}
    if args.source in ("auto", "yfinance"):
        try:
            data = load_yfinance(args.start, args.end)
        except Exception as e:  # noqa: BLE001
            print(f"  yfinance unavailable: {e}")
        if not data and args.source == "yfinance":
            raise SystemExit("yfinance returned no data")
    if not data:
        print("  -> using offline CSVs in data/raw/")
        data = load_offline(out / "raw")
    for k, (df, t) in data.items():
        print(f"  {k:8s} {t:12s} {df.index[0].date()} -> {df.index[-1].date()}  {len(df)} bars")

    print("[2/5] Building sliding windows + deterministic labels")
    allw = build_windows(data, args.window, args.stride)
    print(f"  windows: {len(allw)}  labeled: {allw['label'].notna().sum()}")
    print(allw.groupby(["split", "label"]).size().unstack(0).reindex(CLASSES))

    print("[3/5] Balancing classes")
    meta = balance(allw[allw["label"].notna()], args.per_class, args.seed)

    print("[4/5] Rendering images")
    img_root = out / "images"
    if img_root.exists():
        shutil.rmtree(img_root)
    paths = []
    for r in meta.itertuples():
        df = data[r.asset][0]
        win = df.iloc[r.start_idx:r.start_idx + r.n_bars]
        p = img_root / r.split / r.label / f"{r.asset}_{r.start_date}_{r.end_date}.png"
        render_candles(win, p, args.img_size)
        paths.append(str(p.relative_to(ROOT)))
    meta["filepath"] = paths
    meta.insert(0, "image_id", range(len(meta)))
    meta.to_csv(out / "metadata.csv", index=False)
    allw.to_csv(out / "all_windows_features.csv", index=False)

    print("[5/5] Summaries + sample images for the web app")
    save_summary(meta, allw, ROOT / "outputs" / "dataset")
    samples = ROOT / "samples"
    if samples.exists():
        shutil.rmtree(samples)
    samples.mkdir()
    for c in CLASSES:
        rows = meta[(meta["split"] == "test") & (meta["label"] == c)].sample(2, random_state=7)
        for k, r in enumerate(rows.itertuples(), 1):
            shutil.copy(ROOT / r.filepath, samples / f"{c}_{k}.png")
    print(pd.read_csv(ROOT / "outputs" / "dataset" / "dataset_class_distribution.csv").to_string(index=False))
    print("Done.")


if __name__ == "__main__":
    main()
