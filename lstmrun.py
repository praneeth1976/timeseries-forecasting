"""
inference.py — Run saved LSTM models on test data & regenerate all plots
=========================================================================
Prerequisites (must have already run the main training script):
  models/best_aapl_A.pt         ← Model A weights
  models/best_aapl_B.pt         ← Model B weights
  data/market_v5.parquet        ← Market index data
  data/news_aapl_v4.parquet     ← Filtered news articles
  data/emb_aapl_v4.npy          ← FinBERT embeddings (768-dim)
  data/sent_aapl_v4.npy         ← FinBERT sentiment scores
  data/dates_aapl_v4.parquet    ← Embedding dates
  data/close_prices_stock.npy   ← Raw close prices (for PnL)

Usage:
  python inference.py                   # use default TICKER=AAPL
  python inference.py --ticker TSLA     # override ticker

Outputs:
  plots/aapl_inf_01_price.png           — Actual vs predicted close price
  plots/aapl_inf_02_horizon.png         — MAE + direction accuracy by horizon
  plots/aapl_inf_03_pnl.png             — Strategy PnL (A vs B vs Buy&Hold)
  plots/aapl_inf_04_summary.png         — Key metrics bar chart
  plots/aapl_inf_05_fan.png             — Non-overlapping 10-day forecast fan
  plots/aapl_inf_06_sentiment.png       — Sentiment + price + volume
  plots/aapl_inf_07_confusion.png       — Confusion matrices (A vs B)
  plots/aapl_inf_08_return_scatter.png  — Scatter: predicted vs actual return
  models/inference_results_aapl.json   — All metrics saved as JSON
"""

import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from scipy.stats import pearsonr
from sklearn.metrics import (mean_absolute_error, accuracy_score,
                              confusion_matrix, ConfusionMatrixDisplay)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from statsmodels.tsa.stattools import adfuller
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import yfinance as yf

warnings.filterwarnings("ignore")

# ── Parse args ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--ticker", default="AAPL")
parser.add_argument("--threshold", type=float, default=0.55,
                    help="Trade only when P(up) > threshold or P(up) < 1-threshold")
args = parser.parse_args()

TICKER          = args.ticker.upper()
TRADE_THRESHOLD = args.threshold

# ── Config (must match training script exactly) ───────────────────────────────
START_DATE    = "2021-01-01"
END_DATE      = "2023-12-31"
SEQ_LEN       = 30
PRED_LEN      = 10
EMBED_DIM     = 768
NEWS_PROJ_DIM = 16
HIDDEN_DIM    = 64
N_LAYERS      = 4
DROPOUT       = 0.2
BATCH         = 32

PRICE_COLS = ["Open", "High", "Low", "Close", "Volume"]

STOCK_FEAT = [
    "ret_close","ret_volume",
    "rsi_14","rsi_7",
    "macd","macd_signal","macd_hist",
    "bb_pct","bb_width",
    "atr_pct","vol_ratio","vol_spike",
    "price_to_sma20","price_to_sma50",
    "high_low_range","intraday_ret","gap_ret",
    "ret_lag1","ret_lag2","ret_lag5",
    "month_sin","month_cos","regime",
]
MARKET_FEAT = ["spy_ret","qqq_ret","vix_norm","spy_vol_ratio"]
SENT_FEAT   = [
    "sent_compound","sent_strength",
    "news_count_norm","news_spike",
    "sent_compound_ma3","sent_momentum",
]
FULL_FEAT      = STOCK_FEAT + MARKET_FEAT
TECH_ONLY_FEAT = STOCK_FEAT + MARKET_FEAT

N_FEAT_TECH = len(TECH_ONLY_FEAT)
N_FEAT_FULL = len(FULL_FEAT) + NEWS_PROJ_DIM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
for d in ["plots", "models"]: Path(d).mkdir(exist_ok=True)

# ── Colour palette ────────────────────────────────────────────────────────────
CA_PRED = "#FF1744"
CB_PRED = "#AA00FF"
C_TRUE  = "#1565C0"
C_NAIVE = "#757575"
C_UP    = "#43A047"
C_DN    = "#C62828"

# ═══════════════════════════════════════════════════════════════════════════════
# 1.  Rebuild features (identical to training)
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[1/5] Rebuilding features for {TICKER} …")

stock = yf.download(TICKER, start=START_DATE, end=END_DATE, progress=False)
if isinstance(stock.columns, pd.MultiIndex):
    stock.columns = stock.columns.get_level_values(0)
stock = stock[PRICE_COLS].dropna()
stock.index = pd.to_datetime(stock.index); stock.index.name = "Date"

market_df = pd.read_parquet("data/market_v5.parquet")

def rsi(s, p=14):
    d = s.diff(); g = d.clip(lower=0).rolling(p).mean()
    l = (-d.clip(upper=0)).rolling(p).mean()
    return 100 - 100 / (1 + g / (l + 1e-10))

def atr_fn(df, p=14):
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"]  - df["Close"].shift()).abs()
    return pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(p).mean()

feat = pd.DataFrame(index=stock.index)
feat["ret_close"]      = np.log(stock["Close"] / stock["Close"].shift(1))
feat["ret_volume"]     = np.log(stock["Volume"] / stock["Volume"].shift(1).clip(lower=1))
feat["rsi_14"]         = rsi(stock["Close"], 14)
feat["rsi_7"]          = rsi(stock["Close"], 7)
ema12 = stock["Close"].ewm(span=12).mean(); ema26 = stock["Close"].ewm(span=26).mean()
feat["macd"]           = ema12 - ema26
feat["macd_signal"]    = feat["macd"].ewm(span=9).mean()
feat["macd_hist"]      = feat["macd"] - feat["macd_signal"]
sma20 = stock["Close"].rolling(20).mean(); std20 = stock["Close"].rolling(20).std()
bb_u  = sma20 + 2*std20; bb_l = sma20 - 2*std20
feat["bb_pct"]         = (stock["Close"] - bb_l) / (bb_u - bb_l + 1e-10)
feat["bb_width"]       = (bb_u - bb_l) / (sma20 + 1e-10)
feat["atr_pct"]        = atr_fn(stock, 14) / stock["Close"]
vol20 = stock["Volume"].rolling(20).mean()
feat["vol_ratio"]      = stock["Volume"] / (vol20 + 1e-10)
feat["vol_spike"]      = (stock["Volume"] > vol20 * 2).astype(float)
feat["price_to_sma20"] = stock["Close"] / sma20
feat["price_to_sma50"] = stock["Close"] / stock["Close"].rolling(50).mean()
feat["high_low_range"] = (stock["High"] - stock["Low"]) / stock["Close"]
feat["intraday_ret"]   = np.log(stock["Close"] / stock["Open"])
feat["gap_ret"]        = np.log(stock["Open"] / stock["Close"].shift(1))
feat["ret_lag1"]       = feat["ret_close"].shift(1)
feat["ret_lag2"]       = feat["ret_close"].shift(2)
feat["ret_lag5"]       = feat["ret_close"].shift(5)
feat["month_sin"]      = np.sin(2*np.pi*stock.index.month/12)
feat["month_cos"]      = np.cos(2*np.pi*stock.index.month/12)
roll60 = stock["Close"].pct_change(60)
feat["regime"]         = np.where(roll60 > 0.10, 1., np.where(roll60 < -0.10, -1., 0.))
mkt = market_df.reindex(stock.index, method="ffill")
feat["spy_ret"]        = np.log(mkt["SPY"] / mkt["SPY"].shift(1))
feat["qqq_ret"]        = np.log(mkt["QQQ"] / mkt["QQQ"].shift(1))
feat["vix_norm"]       = mkt["VIX"] / 100
feat["spy_vol_ratio"]  = mkt["SPY"] / mkt["SPY"].rolling(20).mean()

feat = feat.replace([np.inf, -np.inf], np.nan).dropna()
stock = stock.loc[feat.index]
print(f"  ✓ {len(feat)} trading days")

# ═══════════════════════════════════════════════════════════════════════════════
# 2.  Rebuild sentiment features (identical to training)
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[2/5] Loading cached FinBERT outputs …")

df_n       = pd.read_parquet(f"data/news_{TICKER.lower()}_v4.parquet")
embeddings = np.load(f"data/emb_{TICKER.lower()}_v4.npy")
sentiments = np.load(f"data/sent_{TICKER.lower()}_v4.npy")
embed_dates= pd.read_parquet(f"data/dates_{TICKER.lower()}_v4.parquet")
print(f"  ✓ {len(embeddings):,} articles | {df_n['Date'].nunique()} unique days")

sd = pd.DataFrame(sentiments, columns=["pos","neg","neu"])
sd["Date"] = pd.to_datetime(embed_dates["Date"].values)
daily_s = sd.groupby("Date").agg(
    sent_pos=("pos","mean"), sent_neg=("neg","mean"), sent_neu=("neu","mean"))
daily_s["sent_compound"] = daily_s["sent_pos"] - daily_s["sent_neg"]
daily_s["sent_strength"] = daily_s[["sent_pos","sent_neg"]].max(axis=1)
nc = df_n.groupby("Date").size().to_frame("news_count")
daily_s = daily_s.join(nc, how="left").fillna(0)

emb_cols = [f"emb_{i}" for i in range(EMBED_DIM)]
ed = pd.DataFrame(embeddings, columns=emb_cols)
ed["Date"] = sd["Date"]
daily_emb = ed.groupby("Date")[emb_cols].mean()

idx = feat.index
sa = daily_s.reindex(idx).fillna(
    {"sent_pos":0.33,"sent_neg":0.33,"sent_neu":0.34,
     "sent_compound":0.0,"sent_strength":0.33,"news_count":0})
ea = daily_emb.reindex(idx).fillna(0.0)
avg_nc = sa["news_count"].rolling(20, min_periods=1).mean()
sa["news_count_norm"] = sa["news_count"] / (avg_nc + 1e-9)
sa["news_spike"]      = (sa["news_count"] > avg_nc * 2).astype(float)
sa["sent_compound_ma3"]= sa["sent_compound"].rolling(3, min_periods=1).mean()
sa["sent_momentum"]   = sa["sent_compound"] - sa["sent_compound_ma3"]

# ═══════════════════════════════════════════════════════════════════════════════
# 3.  Scale + PCA + build test arrays
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[3/5] Scaling and splitting …")

full_df = pd.concat(
    [stock[PRICE_COLS], feat[FULL_FEAT], sa[SENT_FEAT], ea], axis=1).dropna()
idx_f = full_df.index

feat_data_full = full_df[FULL_FEAT].values.astype(np.float32)
feat_data_tech = full_df[TECH_ONLY_FEAT].values.astype(np.float32)
emb_data       = full_df[emb_cols].values.astype(np.float32)

n = len(full_df); train_end = int(n*0.70); val_end = int(n*0.85)

# ── Scale (fit on train, transform all) ──────────────────────────────────────
fs_full = StandardScaler().fit(feat_data_full[:train_end])
fs_tech = StandardScaler().fit(feat_data_tech[:train_end])
emb_sc  = StandardScaler().fit(emb_data[:train_end])

Xf_full = fs_full.transform(feat_data_full)
Xf_tech = fs_tech.transform(feat_data_tech)
Xe      = emb_sc.transform(emb_data)

pca = PCA(n_components=NEWS_PROJ_DIM, random_state=42)
pca.fit(Xe[:train_end])
Xn = pca.transform(Xe).astype(np.float32)

XA = np.concatenate([Xf_full, Xn], axis=1).astype(np.float32)  # Model A
XB = Xf_tech.astype(np.float32)                                  # Model B

# ── Extract test slices ───────────────────────────────────────────────────────
XA_te = XA[val_end:]; XB_te = XB[val_end:]
raw_te = feat["ret_close"].iloc[val_end:].values

ret_idx_full = FULL_FEAT.index("ret_close")
ret_idx_tech = TECH_ONLY_FEAT.index("ret_close")
mean_A, scale_A = fs_full.mean_[ret_idx_full], fs_full.scale_[ret_idx_full]
mean_B, scale_B = fs_tech.mean_[ret_idx_tech], fs_tech.scale_[ret_idx_tech]

def make_targets(X_sc, ret_idx, raw_ret):
    N = len(X_sc) - SEQ_LEN - PRED_LEN + 1
    y_ret = np.stack([X_sc[i+SEQ_LEN : i+SEQ_LEN+PRED_LEN, ret_idx]
                      for i in range(N)]).astype(np.float32)
    y_dir = (np.stack([raw_ret[i+SEQ_LEN : i+SEQ_LEN+PRED_LEN]
                       for i in range(N)]) > 0).astype(np.int64)
    return y_ret, y_dir

yA_te, ydA_te = make_targets(XA_te, ret_idx_full, raw_te)
yB_te, ydB_te = make_targets(XB_te, ret_idx_tech, raw_te)
print(f"  Test windows: {len(yA_te)} | Features A={XA_te.shape[1]}, B={XB_te.shape[1]}")

# ═══════════════════════════════════════════════════════════════════════════════
# 4.  Model definition + load weights + inference
# ═══════════════════════════════════════════════════════════════════════════════
class DeepBiLSTM(nn.Module):
    def __init__(self, n_feat, hidden, n_layers, dropout, pred_len):
        super().__init__()
        self.lstm   = nn.LSTM(n_feat, hidden, n_layers, batch_first=True,
                              dropout=dropout, bidirectional=True)
        flat = hidden * 2
        self.norm   = nn.LayerNorm(flat)
        self.drop   = nn.Dropout(dropout)
        self.shared = nn.Sequential(
            nn.Linear(flat, flat),  nn.GELU(),
            nn.Dropout(dropout*0.5),
            nn.Linear(flat, flat//2), nn.GELU(),
            nn.Dropout(dropout*0.5))
        self.reg  = nn.Linear(flat//2, pred_len)
        self.cls  = nn.Linear(flat//2, pred_len*2)
        self.pred_len = pred_len

    def forward(self, x):
        out, _ = self.lstm(x)
        h = self.drop(self.norm(out[:, -1, :]))
        s = self.shared(h)
        return self.reg(s), self.cls(s).view(-1, self.pred_len, 2)


class StockDataset(Dataset):
    def __init__(self, X, y_ret, y_dir):
        self.X = torch.tensor(X,     dtype=torch.float32)
        self.y = torch.tensor(y_ret, dtype=torch.float32)
        self.d = torch.tensor(y_dir, dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return self.X[i:i+SEQ_LEN], self.y[i], self.d[i]


def load_model(tag, n_feat):
    m = DeepBiLSTM(n_feat, HIDDEN_DIM, N_LAYERS, DROPOUT, PRED_LEN).to(DEVICE)
    path = f"models/best_{TICKER.lower()}_{tag}.pt"
    m.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    m.eval()
    print(f"  ✓ Loaded {path}")
    return m

print(f"\n[4/5] Loading saved models …")
model_A = load_model("A", N_FEAT_FULL)
model_B = load_model("B", N_FEAT_TECH)

def run_inference(model, X_te, y_te, yd_te, mean_ret, scale_ret, label):
    """Run model on test set, return dict of metrics + arrays."""
    dl = DataLoader(StockDataset(X_te, y_te, yd_te), BATCH, shuffle=False)
    pred_sc=[]; pred_cls=[]; pred_prob=[]; true_sc=[]; true_dir=[]
    with torch.no_grad():
        for x, y_ret, y_dir in dl:
            pr, pc = model(x.to(DEVICE))
            prob   = torch.softmax(pc, dim=-1)[:, :, 1]
            pred_sc.append(pr.cpu().numpy())
            pred_cls.append(pc.argmax(-1).cpu().numpy())
            pred_prob.append(prob.cpu().numpy())
            true_sc.append(y_ret.numpy())
            true_dir.append(y_dir.numpy())

    pred_sc  = np.concatenate(pred_sc)
    pred_cls = np.concatenate(pred_cls)
    pred_prob= np.concatenate(pred_prob)
    true_sc  = np.concatenate(true_sc)
    true_dir = np.concatenate(true_dir)

    pred_ret = pred_sc  * scale_ret + mean_ret
    true_ret = true_sc  * scale_ret + mean_ret

    # Reconstruct price paths from cumulative returns
    close_all = np.load("data/close_prices_stock.npy")
    sidx = val_end + SEQ_LEN - 1
    spx  = close_all[sidx : sidx + len(pred_ret)]

    def integrate(ret, start):
        px = np.zeros_like(ret)
        for h in range(ret.shape[1]):
            base = start if h == 0 else px[:, h-1]
            px[:, h] = base * np.exp(ret[:, h])
        return px

    pp  = integrate(pred_ret, spx)
    tp  = integrate(true_ret, spx)
    np_ = spx[:, None].repeat(PRED_LEN, axis=1)

    # Confidence-filtered strategy
    p1  = pred_prob[:, 0]
    pos = np.where(p1 > TRADE_THRESHOLD, 1,
          np.where(p1 < (1 - TRADE_THRESHOLD), -1, 0))
    sr  = np.where(pos == 1,  true_ret[:, 0],
          np.where(pos == -1, -true_ret[:, 0], 0.))
    cum_s = (1 + sr).cumprod()
    cum_h = (1 + true_ret[:, 0]).cumprod()

    sharpe_s = sr.mean() / (sr.std() + 1e-10) * np.sqrt(252)
    sharpe_h = true_ret[:,0].mean() / (true_ret[:,0].std() + 1e-10) * np.sqrt(252)
    win_rate = (sr[pos != 0] > 0).mean() * 100 if (pos != 0).sum() > 0 else 0.
    n_trades = int((pos != 0).sum())
    r1, _    = pearsonr(true_ret[:,0], pred_ret[:,0])

    mae_h    = [mean_absolute_error(tp[:,h], pp[:,h])  for h in range(PRED_LEN)]
    nmae_h   = [mean_absolute_error(tp[:,h], np_[:,h]) for h in range(PRED_LEN)]
    dir_h    = [(pred_cls[:,h] == true_dir[:,h]).mean()*100 for h in range(PRED_LEN)]

    print(f"\n  ── {label} ─────────────────────────────────────────")
    print(f"     Dir Acc 1-step : {dir_h[0]:.2f}%")
    print(f"     MAE 1-step     : {mae_h[0]:.4f} USD")
    print(f"     MAE all        : {np.mean(mae_h):.4f} USD")
    print(f"     Pearson r      : {r1:.4f}")
    print(f"     Sharpe (strat) : {sharpe_s:.3f}   Buy&Hold: {sharpe_h:.3f}")
    print(f"     Win Rate       : {win_rate:.1f}%   N trades: {n_trades}")

    return dict(
        pred_ret=pred_ret, true_ret=true_ret,
        pred_price=pp, true_price=tp, naive_price=np_,
        pred_cls=pred_cls, pred_prob=pred_prob, true_dir=true_dir,
        pos=pos, sr=sr, cum_s=cum_s, cum_h=cum_h,
        sharpe_s=sharpe_s, sharpe_h=sharpe_h, win_rate=win_rate,
        n_trades=n_trades, dir1=dir_h[0], r1=r1,
        mae1=mae_h[0], mae_all=np.mean(mae_h),
        mape=np.mean(np.abs((tp.flatten()-pp.flatten())/(np.abs(tp.flatten())+1e-6)))*100,
        mae_h=mae_h, nmae_h=nmae_h, dir_h=dir_h, start_px=spx,
    )

print(f"\n[4/5] Running inference …")
resA = run_inference(model_A, XA_te, yA_te, ydA_te, mean_A, scale_A, "Model A  (News+Tech)")
resB = run_inference(model_B, XB_te, yB_te, ydB_te, mean_B, scale_B, "Model B  (Tech only)")

# ── Summary table ─────────────────────────────────────────────────────────────
test_dates = stock.index[val_end+SEQ_LEN-1 : val_end+SEQ_LEN-1+len(resA["pred_price"])]
print(f"\n{'═'*80}")
print(f"{'Metric':<30} {'A (News+Tech)':>18} {'B (Tech only)':>16} {'News Δ':>10}")
print(f"{'═'*80}")
rows = [
    ("MAE 1-step (USD)",       "mae1",    "lower"),
    ("MAE all horizons (USD)", "mae_all", "lower"),
    ("MAPE % (all)",           "mape",    "lower"),
    ("Pearson r (1-step)",     "r1",      "higher"),
    ("Dir Acc 1-step (%)",     "dir1",    "higher"),
    ("Sharpe (strategy)",      "sharpe_s","higher"),
    ("Win Rate (%)",           "win_rate","higher"),
]
for label, key, better_if in rows:
    va = resA[key]; vb = resB[key]
    if better_if == "lower":
        delta = vb - va
        verdict = "↑ news helps" if delta > 0 else "↓ news hurts"
    else:
        delta = va - vb
        verdict = "↑ news helps" if delta > 0 else "↓ news hurts"
    print(f"{label:<30} {va:>18.4f} {vb:>16.4f} {delta:>+9.4f}  {verdict}")
print(f"{'═'*80}")
print(f"  Dir acc improvement  : {resA['dir1']-resB['dir1']:+.1f} pp from news")
print(f"  MAE improvement      : {(resB['mae1']-resA['mae1'])/resB['mae1']*100:+.1f}% from news")

# ═══════════════════════════════════════════════════════════════════════════════
# 5.  Generate 8 plots
# ═══════════════════════════════════════════════════════════════════════════════
plt.style.use("seaborn-v0_8-darkgrid")
print(f"\n[5/5] Generating plots …")
P = TICKER.lower()

# ── Plot 1: Actual vs Predicted price ─────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(18, 10), height_ratios=[3,1], sharey="row")
fig.suptitle(f"{TICKER} — Actual vs Predicted Close Price (Test Set)",
             fontsize=14, fontweight="bold")
for col, (res, label, c) in enumerate([
        (resA, "Model A: News+Tech", CA_PRED),
        (resB, "Model B: Tech only", CB_PRED)]):
    ax = axes[0, col]
    ax.plot(test_dates, res["true_price"][:,0], color=C_TRUE,  lw=2.0, label="Actual",    zorder=3)
    ax.plot(test_dates, res["pred_price"][:,0], color=c,       lw=1.5, alpha=0.85,
            label=f"Predicted  MAPE={res['mape']:.2f}%", zorder=4)
    ax.fill_between(test_dates, res["true_price"][:,0], res["pred_price"][:,0],
                    where=(res["pred_price"][:,0] >= res["true_price"][:,0]),
                    alpha=0.10, color=c)
    ax.fill_between(test_dates, res["true_price"][:,0], res["pred_price"][:,0],
                    where=(res["pred_price"][:,0] <  res["true_price"][:,0]),
                    alpha=0.10, color=C_TRUE)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax.set_title(label, fontweight="bold", fontsize=11)
    ax.legend(fontsize=8)
    ax.text(0.99, 0.04,
            f"MAE={res['mae1']:.2f}  Dir={res['dir1']:.1f}%\n"
            f"Sharpe={res['sharpe_s']:.2f}  r={res['r1']:.3f}",
            transform=ax.transAxes, fontsize=8, ha="right",
            bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    if col == 0: ax.set_ylabel("Price (USD)")
    ax2 = axes[1, col]
    err = res["pred_price"][:,0] - res["true_price"][:,0]
    ax2.bar(test_dates, err, color=np.where(err>=0, c, C_TRUE), alpha=0.7, width=1.5)
    ax2.axhline(0, color="black", lw=0.8, ls="--")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha="right")
    if col == 0: ax2.set_ylabel("Error (USD)")
fig.tight_layout()
fig.savefig(f"plots/{P}_inf_01_price.png", dpi=150, bbox_inches="tight")
plt.close(); print(f"  Saved: {P}_inf_01_price.png")

# ── Plot 2: MAE + Direction accuracy by horizon ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
x = np.arange(1, PRED_LEN+1); w = 0.25
ax = axes[0]
ax.bar(x-w, resA["mae_h"], w, color=CA_PRED, label="A: News+Tech", alpha=0.85)
ax.bar(x,   resB["mae_h"], w, color=CB_PRED, label="B: Tech only",  alpha=0.85)
ax.bar(x+w, resA["nmae_h"],w, color=C_NAIVE, label="Naive (no change)", alpha=0.70)
for h in range(PRED_LEN):
    delta = resB["mae_h"][h] - resA["mae_h"][h]
    ax.text(h+1-w/2, max(resA["mae_h"][h], resB["mae_h"][h])+0.05,
            f"{delta:+.2f}", ha="center", fontsize=7,
            color=C_UP if delta > 0 else C_DN)
ax.set_xlabel("Horizon (days)"); ax.set_ylabel("MAE (USD)")
ax.set_title(f"{TICKER} — MAE by Horizon\n(+Δ means news reduces error)", fontweight="bold")
ax.set_xticks(x); ax.legend(fontsize=8)

ax = axes[1]
ax.plot(x, resA["dir_h"], color=CA_PRED, lw=2, marker="o", ms=6, label="A: News+Tech")
ax.plot(x, resB["dir_h"], color=CB_PRED, lw=2, marker="s", ms=6, label="B: Tech only")
ax.axhline(50, color="black", ls="--", lw=1.5, label="Random (50%)")
ax.fill_between(x, resA["dir_h"], resB["dir_h"],
                where=np.array(resA["dir_h"]) > np.array(resB["dir_h"]),
                alpha=0.15, color=C_UP, label="News helps direction")
ax.fill_between(x, resA["dir_h"], resB["dir_h"],
                where=np.array(resA["dir_h"]) <= np.array(resB["dir_h"]),
                alpha=0.15, color=C_DN, label="Tech-only better")
ax.set_ylim(35, 80)
ax.set_xlabel("Horizon (days)"); ax.set_ylabel("Directional Accuracy (%)")
ax.set_title(f"{TICKER} — Directional Accuracy by Horizon", fontweight="bold")
ax.set_xticks(x); ax.legend(fontsize=8)
fig.suptitle(f"{TICKER} — Forecast Quality Across Horizons", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(f"plots/{P}_inf_02_horizon.png", dpi=150, bbox_inches="tight")
plt.close(); print(f"  Saved: {P}_inf_02_horizon.png")

# ── Plot 3: Strategy PnL ──────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(test_dates, (resA["cum_s"]-1)*100, color=CA_PRED, lw=2.2,
        label=f"A: News+Tech  Sharpe={resA['sharpe_s']:.2f}  Trades={resA['n_trades']}")
ax.plot(test_dates, (resB["cum_s"]-1)*100, color=CB_PRED, lw=2.2,
        label=f"B: Tech only  Sharpe={resB['sharpe_s']:.2f}  Trades={resB['n_trades']}")
ax.plot(test_dates, (resA["cum_h"]-1)*100, color=C_NAIVE, lw=1.5, ls="--",
        label=f"Buy & Hold  Sharpe={resA['sharpe_h']:.2f}")
ax.axhline(0, color="black", lw=0.7, ls=":")
ax.fill_between(test_dates, (resA["cum_s"]-1)*100, 0,
                where=((resA["cum_s"]-1)*100 >= 0), alpha=0.08, color=CA_PRED)
ax.fill_between(test_dates, (resA["cum_s"]-1)*100, 0,
                where=((resA["cum_s"]-1)*100 <  0), alpha=0.08, color=C_DN)
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
ax.set_ylabel("Cumulative Return"); ax.legend(fontsize=10)
ax.set_title(f"{TICKER} — Confidence-Filtered Strategy PnL  "
             f"(threshold={TRADE_THRESHOLD})", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(f"plots/{P}_inf_03_pnl.png", dpi=150, bbox_inches="tight")
plt.close(); print(f"  Saved: {P}_inf_03_pnl.png")

# ── Plot 4: Summary metrics bar chart ─────────────────────────────────────────
metrics_compare = {
    "MAE 1-step\n(USD, lower=better)": (-resA["mae1"],  -resB["mae1"]),
    "Dir Acc\n1-step (%)":             ( resA["dir1"],   resB["dir1"]),
    "Pearson r\n(×100)":               ( resA["r1"]*100, resB["r1"]*100),
    "Sharpe\nRatio":                   ( resA["sharpe_s"],resB["sharpe_s"]),
    "Win Rate\n(%)":                   ( resA["win_rate"],resB["win_rate"]),
}
fig, ax = plt.subplots(figsize=(12, 6))
labels = list(metrics_compare.keys())
vals_A = [v[0] for v in metrics_compare.values()]
vals_B = [v[1] for v in metrics_compare.values()]
x_ = np.arange(len(labels)); w_ = 0.35
bars_A = ax.bar(x_-w_/2, vals_A, w_, color=CA_PRED, alpha=0.85, label="A: News+Tech")
bars_B = ax.bar(x_+w_/2, vals_B, w_, color=CB_PRED, alpha=0.85, label="B: Tech only")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x_); ax.set_xticklabels(labels, fontsize=9)
ax.set_title(f"{TICKER} — Model Comparison Summary (MAE shown negative: higher = better)",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
for bar in list(bars_A) + list(bars_B):
    h = bar.get_height()
    ax.text(bar.get_x()+bar.get_width()/2, h + 0.08*abs(h),
            f"{h:.2f}", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(f"plots/{P}_inf_04_summary.png", dpi=150, bbox_inches="tight")
plt.close(); print(f"  Saved: {P}_inf_04_summary.png")

# ── Plot 5: Fan chart (non-overlapping 10-day forecast windows) ────────────────
fig, axes = plt.subplots(1, 2, figsize=(20, 7))
fig.suptitle(f"{TICKER} — {PRED_LEN}-Day Non-Overlapping Forecast Fan (Last 120 days)",
             fontsize=13, fontweight="bold")
for col, (res, label, c) in enumerate([
        (resA, "A: News+Tech", CA_PRED),
        (resB, "B: Tech only", CB_PRED)]):
    ax = axes[col]
    ax.set_title(label, fontweight="bold", fontsize=12, color=c)
    N_SHOW = min(120, len(res["pred_price"]))
    is_    = len(res["pred_price"]) - N_SHOW
    ax.plot(test_dates[is_:is_+N_SHOW],
            res["true_price"][is_:is_+N_SHOW, 0],
            color=C_TRUE, lw=2.2, label="Actual Close", zorder=5)
    n_wins = 0
    for i in range(0, N_SHOW, PRED_LEN):
        w = is_ + i
        if w >= len(res["pred_price"]): break
        win_dates = pd.bdate_range(test_dates[w], periods=PRED_LEN)
        alpha = 0.75 if n_wins % 2 == 0 else 0.55
        ax.plot(win_dates, res["pred_price"][w,:], color=c, lw=2.0, alpha=alpha,
                marker="o", ms=3, markerfacecolor=c, markeredgewidth=0)
        actual_slice = res["true_price"][w:w+PRED_LEN, 0]
        if len(actual_slice) == PRED_LEN:
            ax.fill_between(win_dates, actual_slice, res["pred_price"][w,:],
                            alpha=0.08, color=c)
        n_wins += 1
    ax.plot([], [], color=c, lw=2, marker="o", ms=4,
            label=f"{PRED_LEN}-day windows ({n_wins} non-overlapping)")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax.set_ylabel("Price (USD)"); ax.legend(fontsize=9, loc="upper left")
    ax.text(0.99, 0.04, f"MAPE={res['mape']:.2f}%  MAE(all)={res['mae_all']:.2f}",
            transform=ax.transAxes, fontsize=9, ha="right",
            bbox=dict(boxstyle="round", fc="white", alpha=0.85))
fig.tight_layout()
fig.savefig(f"plots/{P}_inf_05_fan.png", dpi=150, bbox_inches="tight")
plt.close(); print(f"  Saved: {P}_inf_05_fan.png")

# ── Plot 6: Sentiment + Price + Volume ────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
axes[0].plot(stock.index, stock["Close"].values, color=C_TRUE, lw=1.5)
axes[0].set_ylabel(f"{TICKER} Close (USD)")
axes[0].set_title(f"{TICKER} Close Price", fontweight="bold")
axes[1].bar(sa.index, sa["sent_compound"],
            color=np.where(sa["sent_compound"] > 0, C_UP, C_DN), alpha=0.5, width=1)
axes[1].plot(sa.index, sa["sent_compound"].rolling(10).mean(),
             color="black", lw=1.5, label="10-day MA")
axes[1].axhline(0, color="black", lw=0.5, ls="--")
axes[1].set_ylabel("FinBERT Sentiment"); axes[1].legend()
axes[1].set_title(f"Daily Sentiment (Positive − Negative)", fontweight="bold")
axes[2].bar(sa.index, sa["news_count"], color=CA_PRED, alpha=0.6, width=1)
avg_nc_f = sa["news_count"].rolling(20, min_periods=1).mean()
axes[2].plot(sa.index, avg_nc_f*2, color="black", lw=1, ls="--", label="2× avg (spike)")
axes[2].set_ylabel("Article Count"); axes[2].legend()
axes[2].set_title("Daily News Volume", fontweight="bold")
axes[2].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.setp(axes[2].xaxis.get_majorticklabels(), rotation=30, ha="right")
fig.suptitle(f"{TICKER} — Price + Sentiment + News Volume",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(f"plots/{P}_inf_06_sentiment.png", dpi=150, bbox_inches="tight")
plt.close(); print(f"  Saved: {P}_inf_06_sentiment.png")

# ── Plot 7: Confusion matrices (direction prediction) ─────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(f"{TICKER} — Directional Prediction Confusion Matrix (1-step)",
             fontsize=13, fontweight="bold")
for col, (res, label) in enumerate([(resA, "Model A: News+Tech"),
                                     (resB, "Model B: Tech only")]):
    cm = confusion_matrix(res["true_dir"][:,0], res["pred_cls"][:,0])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Down","Up"])
    disp.plot(ax=axes[col], colorbar=False,
              cmap="Blues" if col==0 else "Purples")
    axes[col].set_title(f"{label}\n"
                        f"Accuracy={accuracy_score(res['true_dir'][:,0], res['pred_cls'][:,0])*100:.1f}%",
                        fontweight="bold")
fig.tight_layout()
fig.savefig(f"plots/{P}_inf_07_confusion.png", dpi=150, bbox_inches="tight")
plt.close(); print(f"  Saved: {P}_inf_07_confusion.png")

# ── Plot 8: Scatter — predicted vs actual return ──────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(f"{TICKER} — Predicted vs Actual Log Return (1-step)",
             fontsize=13, fontweight="bold")
for col, (res, label, c) in enumerate([
        (resA, "Model A: News+Tech", CA_PRED),
        (resB, "Model B: Tech only", CB_PRED)]):
    ax = axes[col]
    tr, pr = res["true_ret"][:,0], res["pred_ret"][:,0]
    lims   = [min(tr.min(), pr.min())*1.1, max(tr.max(), pr.max())*1.1]
    ax.scatter(tr, pr, alpha=0.3, s=15, color=c)
    ax.plot(lims, lims, color="black", lw=1.2, ls="--", label="Perfect forecast")
    # Regression line
    m, b = np.polyfit(tr, pr, 1)
    xs = np.array(lims)
    ax.plot(xs, m*xs+b, color=C_TRUE, lw=1.5, label=f"Fit  r={res['r1']:.3f}")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Actual Log Return"); ax.set_ylabel("Predicted Log Return")
    ax.set_title(label, fontweight="bold")
    ax.legend(fontsize=9)
    ax.text(0.03, 0.94, f"r={res['r1']:.3f}  MAE={res['mae1']:.4f}",
            transform=ax.transAxes, fontsize=9,
            bbox=dict(boxstyle="round", fc="white", alpha=0.85))
fig.tight_layout()
fig.savefig(f"plots/{P}_inf_08_return_scatter.png", dpi=150, bbox_inches="tight")
plt.close(); print(f"  Saved: {P}_inf_08_return_scatter.png")

# ═══════════════════════════════════════════════════════════════════════════════
# Save all metrics to JSON
# ═══════════════════════════════════════════════════════════════════════════════
results = {
    "ticker": TICKER,
    "test_period": {
        "start": str(test_dates[0].date()),
        "end":   str(test_dates[-1].date()),
        "n_windows": len(resA["pred_price"])
    },
    "model_A": {
        "label": "News + Technical",
        "n_features": N_FEAT_FULL,
        "dir_acc_1step":  float(resA["dir1"]),
        "dir_acc_all":    [float(d) for d in resA["dir_h"]],
        "mae_1step":      float(resA["mae1"]),
        "mae_all":        float(resA["mae_all"]),
        "mae_by_horizon": [float(m) for m in resA["mae_h"]],
        "mape":           float(resA["mape"]),
        "pearson_r":      float(resA["r1"]),
        "sharpe_strategy":float(resA["sharpe_s"]),
        "sharpe_buyhold": float(resA["sharpe_h"]),
        "win_rate":       float(resA["win_rate"]),
        "n_trades":       resA["n_trades"],
    },
    "model_B": {
        "label": "Technical only",
        "n_features": N_FEAT_TECH,
        "dir_acc_1step":  float(resB["dir1"]),
        "dir_acc_all":    [float(d) for d in resB["dir_h"]],
        "mae_1step":      float(resB["mae1"]),
        "mae_all":        float(resB["mae_all"]),
        "mae_by_horizon": [float(m) for m in resB["mae_h"]],
        "mape":           float(resB["mape"]),
        "pearson_r":      float(resB["r1"]),
        "sharpe_strategy":float(resB["sharpe_s"]),
        "sharpe_buyhold": float(resB["sharpe_h"]),
        "win_rate":       float(resB["win_rate"]),
        "n_trades":       resB["n_trades"],
    },
    "news_effect": {
        "dir_acc_delta_pp":     float(resA["dir1"] - resB["dir1"]),
        "mae_improvement_pct":  float((resB["mae1"] - resA["mae1"]) / resB["mae1"] * 100),
        "sharpe_delta":         float(resA["sharpe_s"] - resB["sharpe_s"]),
        "pearson_r_delta":      float(resA["r1"] - resB["r1"]),
    },
    "trade_threshold": TRADE_THRESHOLD,
}
out_json = f"models/inference_results_{TICKER.lower()}.json"
json.dump(results, open(out_json, "w"), indent=2)
print(f"\n  ✓ Results saved → {out_json}")

print(f"""
╔══════════════════════════════════════════════════════════════════╗
║  INFERENCE COMPLETE — {TICKER}
╠══════════════════════════════════════════════════════════════════╣
║  Model A (News+Tech):  Dir={resA['dir1']:.1f}%  MAE={resA['mae1']:.3f}  Sharpe={resA['sharpe_s']:.2f}
║  Model B (Tech only):  Dir={resB['dir1']:.1f}%  MAE={resB['mae1']:.3f}  Sharpe={resB['sharpe_s']:.2f}
║  News effect (dir):    {resA['dir1']-resB['dir1']:+.1f} pp
║  News effect (MAE):    {(resB['mae1']-resA['mae1'])/resB['mae1']*100:+.1f}%
╠══════════════════════════════════════════════════════════════════╣
║  Plots saved to  plots/{TICKER.lower()}_inf_01 … _08  (8 plots)
║  Metrics saved → {out_json}
╚══════════════════════════════════════════════════════════════════╝
""")