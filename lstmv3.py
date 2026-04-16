"""
Stock Prediction — News vs No-News LSTM Comparison  (v5)
=========================================================
Trains TWO models on identical data splits:
  Model A : LSTM + FinBERT news features  (full model)
  Model B : LSTM technical-only           (no news, no sentiment)

Both models use IDENTICAL architecture, hyperparameters, and train/val/test splits.
Any difference in results = effect of news.

Also fixes:
  - Deeper LSTM (3 layers, HIDDEN=96) but smaller N_FEAT → reasonable param count
  - Strategy: only trade when |P(up)-0.5| > threshold (not always long)
  - Best model saved by val accuracy (correct)
  - START_DATE = 2014-01-01 for more data
"""

import json, pickle, warnings, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from tqdm import tqdm
from scipy.stats import pearsonr
from statsmodels.tsa.stattools import adfuller

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModel, pipeline
import yfinance as yf
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score

warnings.filterwarnings("ignore")
for d in ["data","models","plots"]: Path(d).mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}\n")

# ── CONFIG ────────────────────────────────────────────────────────────────────
TICKER     = "AAPL"
START_DATE = "2021-01-01"
END_DATE   = "2023-12-31"

SEQ_LEN  = 30
PRED_LEN = 10

EMBED_DIM     = 768
NEWS_PROJ_DIM = 16

PRICE_COLS = ["Open","High","Low","Close","Volume"]

COMPANY_INFO = {
    "AAPL": {
        "name":"Apple",
        "keywords":["apple","iphone","ipad","macbook","ios","tim cook","app store",
                    "airpods","vision pro","apple watch","m1","m2","m3","silicon",
                    "apple tv","siri","face id","touch id","app store"],
        "broad":["smartphone","tablet","wearable","consumer tech","tech giant",
                 "big tech","tech earnings","mobile phone"]
    },
    "TSLA": {
        "name":"Tesla",
        "keywords":["tesla","elon musk","electric vehicle","ev","model 3","model y",
                    "cybertruck","gigafactory","autopilot","full self driving","fsd",
                    "powerwall","supercharger"],
        "broad":["electric car","battery","autonomous driving","ev market","clean energy"]
    },
    "NVDA": {
        "name":"NVIDIA",
        "keywords":["nvidia","gpu","graphics card","ai chip","cuda","jensen huang",
                    "h100","a100","blackwell","hopper","geforce","data center gpu",
                    "rtx","dgx"],
        "broad":["ai hardware","machine learning chip","semiconductor","gpu computing",
                 "ai accelerator","chip shortage"]
    },
    "MSFT": {
        "name":"Microsoft",
        "keywords":["microsoft","windows","azure","office","satya nadella","xbox",
                    "teams","copilot","bing","github","activision","openai","surface",
                    "linkedin","dynamics","sharepoint","power bi","visual studio"],
        "broad":["cloud computing","enterprise software","ai assistant","generative ai",
                 "tech earnings","software giant","big tech"]
    },
    "META": {
        "name":"Meta",
        "keywords":["meta","facebook","instagram","whatsapp","metaverse","zuckerberg",
                    "reels","threads","oculus","quest","llama","ray ban"],
        "broad":["social media","virtual reality","digital advertising","ad revenue"]
    },
}

# Tech features (used by BOTH models)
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

# News features (ONLY Model A)
SENT_FEAT = [
    "sent_compound","sent_strength",
    "news_count_norm","news_spike",
    "sent_compound_ma3","sent_momentum",
]

TECH_ONLY_FEAT = STOCK_FEAT + MARKET_FEAT       # Model B input
FULL_FEAT      = STOCK_FEAT + MARKET_FEAT   # Model A input (before PCA news)

N_FEAT_TECH = len(TECH_ONLY_FEAT)               # Model B feature count
N_FEAT_FULL = len(FULL_FEAT) + NEWS_PROJ_DIM    # Model A feature count

# LSTM — deeper (3 layers) with controlled size
HIDDEN_DIM = 64
N_LAYERS   = 4      # ↑ deeper than before
DROPOUT    = 0.2  # slightly higher dropout for deeper model

BATCH    = 32
EPOCHS   = 200
PATIENCE = 40
LR       = 2e-4
WD       = 1e-3

# Trading threshold (only trade when confident)
TRADE_THRESHOLD = 0.55   # P(up) > 0.58 → long; P(up) < 0.42 → short; else flat

FINBERT_MODEL = "ProsusAI/finbert"
EMBED_BATCH   = 16

NEWS_SOURCES = {
    "sp500_daily_headlines"       : "data/sp500_daily_headlines/*.parquet",
    "bloomberg_reuters"           : "data/bloomberg_reuters/*.parquet",
    "fnspid_news"                 : "data/fnspid_news/*.parquet",
    "yahoo_finance_felixdrinkall" : "data/yahoo_finance_felixdrinkall/*.parquet",
    "cnbc_headlines"              : "data/cnbc_headlines/*.parquet",
    "nyt_headlines_2010_2021"     : "data/nyt_headlines_2010_2021/*.parquet",
    "gold_news_kaggle"            : "data/gold_news_kaggle/*.parquet",
}

# ── 1. STOCK PRICES ───────────────────────────────────────────────────────────
print(f"[1/8] Downloading {TICKER} …")
stock = yf.download(TICKER, start=START_DATE, end=END_DATE, progress=False)
if isinstance(stock.columns, pd.MultiIndex):
    stock.columns = stock.columns.get_level_values(0)
stock = stock[PRICE_COLS].dropna()
stock.index = pd.to_datetime(stock.index); stock.index.name = "Date"
print(f"  ✓ {len(stock)} days  {stock.index[0].date()} → {stock.index[-1].date()}")

# ── 2. MARKET INDICES ─────────────────────────────────────────────────────────
print("\n[2/8] Market indices …")
MC = Path("data/market_v5.parquet")
if not MC.exists():
    parts = {}
    for sym, nm in [("SPY","SPY"),("QQQ","QQQ"),("^VIX","VIX")]:
        df_tmp = yf.download(sym, start=START_DATE, end=END_DATE, progress=False)
        if isinstance(df_tmp.columns, pd.MultiIndex):
            df_tmp.columns = df_tmp.columns.get_level_values(0)
        parts[nm] = df_tmp["Close"]
    market_df = pd.concat(parts, axis=1)
    market_df.index = pd.to_datetime(market_df.index)
    market_df.to_parquet(MC)
else:
    market_df = pd.read_parquet(MC)
print(f"  ✓ {list(market_df.columns)}")

# ── 3. FEATURE ENGINEERING ────────────────────────────────────────────────────
print(f"\n[3/8] Feature engineering …")

def rsi(s, p=14):
    d=s.diff(); g=d.clip(lower=0).rolling(p).mean()
    l=(-d.clip(upper=0)).rolling(p).mean()
    return 100-100/(1+g/(l+1e-10))

def atr_fn(df, p=14):
    hl=df["High"]-df["Low"]
    hc=(df["High"]-df["Close"].shift()).abs()
    lc=(df["Low"] -df["Close"].shift()).abs()
    return pd.concat([hl,hc,lc],axis=1).max(axis=1).rolling(p).mean()

feat = pd.DataFrame(index=stock.index)
feat["ret_close"]      = np.log(stock["Close"]/stock["Close"].shift(1))
feat["ret_volume"]     = np.log(stock["Volume"]/stock["Volume"].shift(1).clip(lower=1))
feat["rsi_14"]         = rsi(stock["Close"],14)
feat["rsi_7"]          = rsi(stock["Close"],7)
ema12=stock["Close"].ewm(span=12).mean(); ema26=stock["Close"].ewm(span=26).mean()
feat["macd"]           = ema12-ema26
feat["macd_signal"]    = feat["macd"].ewm(span=9).mean()
feat["macd_hist"]      = feat["macd"]-feat["macd_signal"]
sma20=stock["Close"].rolling(20).mean(); std20=stock["Close"].rolling(20).std()
bb_u=sma20+2*std20; bb_l=sma20-2*std20
feat["bb_pct"]         = (stock["Close"]-bb_l)/(bb_u-bb_l+1e-10)
feat["bb_width"]       = (bb_u-bb_l)/(sma20+1e-10)
feat["atr_pct"]        = atr_fn(stock,14)/stock["Close"]
vol20=stock["Volume"].rolling(20).mean()
feat["vol_ratio"]      = stock["Volume"]/(vol20+1e-10)
feat["vol_spike"]      = (stock["Volume"]>vol20*2).astype(float)
feat["price_to_sma20"] = stock["Close"]/sma20
feat["price_to_sma50"] = stock["Close"]/stock["Close"].rolling(50).mean()
feat["high_low_range"] = (stock["High"]-stock["Low"])/stock["Close"]
feat["intraday_ret"]   = np.log(stock["Close"]/stock["Open"])
feat["gap_ret"]        = np.log(stock["Open"]/stock["Close"].shift(1))
feat["ret_lag1"]       = feat["ret_close"].shift(1)
feat["ret_lag2"]       = feat["ret_close"].shift(2)
feat["ret_lag5"]       = feat["ret_close"].shift(5)
feat["month_sin"]      = np.sin(2*np.pi*stock.index.month/12)
feat["month_cos"]      = np.cos(2*np.pi*stock.index.month/12)
roll60=stock["Close"].pct_change(60)
feat["regime"]         = np.where(roll60>0.10,1.,np.where(roll60<-0.10,-1.,0.))
mkt=market_df.reindex(stock.index,method="ffill")
feat["spy_ret"]        = np.log(mkt["SPY"]/mkt["SPY"].shift(1))
feat["qqq_ret"]        = np.log(mkt["QQQ"]/mkt["QQQ"].shift(1))
feat["vix_norm"]       = mkt["VIX"]/100
feat["spy_vol_ratio"]  = mkt["SPY"]/mkt["SPY"].rolling(20).mean()

feat = feat.replace([np.inf,-np.inf],np.nan).dropna()
stock= stock.loc[feat.index]; mkt=mkt.reindex(feat.index)

adf_c=adfuller(stock["Close"].values,autolag="AIC")[1]
adf_r=adfuller(feat["ret_close"].values,autolag="AIC")[1]
print(f"  ADF Close p={adf_c:.4f} {'NON-STAT ✗' if adf_c>0.05 else 'STAT ✓'} | "
      f"ret p={adf_r:.6f} {'STAT ✓' if adf_r<0.05 else 'NON-STAT ✗'}")
print(f"  ✓ {len(feat)} days | {N_FEAT_TECH} tech-only / {N_FEAT_FULL} full features")

# ── 4. NEWS ───────────────────────────────────────────────────────────────────
print(f"\n[4/8] Loading {TICKER}-specific news …")
NC = Path(f"data/news_{TICKER.lower()}_v4.parquet")

if not NC.exists():
    from datasets import load_dataset
    all_art=[]
    for src, path in NEWS_SOURCES.items():
        print(f"  {src} …")
        try:
            ds=load_dataset("Brianferrell787/financial-news-multisource",
                            data_files=path,split="train",streaming=True)
            b=[]
            for i,row in enumerate(ds):
                if i>=100000: break
                row["_source"]=src; b.append(row)
            all_art.extend(b); print(f"    ✓ {len(b):,} raw")
        except Exception as e: print(f"    ✗ {e}")

    df_n=pd.DataFrame(all_art)
    dc=next((c for c in df_n.columns if "date" in c.lower()),None)
    df_n["Date"]=pd.to_datetime(df_n[dc],utc=True,errors="coerce")
    df_n=df_n.dropna(subset=["Date"])
    df_n["Date"]=df_n["Date"].dt.tz_localize(None).dt.normalize()
    df_n=df_n[(df_n["Date"]>=START_DATE)&(df_n["Date"]<=END_DATE)]
    tc=next((c for c in df_n.columns if c.lower() in
             ("text","title","headline","content","article")),None)
    if not tc:
        strc=df_n.select_dtypes(include="object").columns.tolist()
        tc=max(strc,key=lambda c:df_n[c].fillna("").astype(str).str.len().mean())
    df_n["text"]=df_n[tc].fillna("").astype(str).str.strip()
    df_n=df_n[df_n["text"].str.len()>30]
    info=COMPANY_INFO[TICKER]
    all_kw=[rf"\b{TICKER}\b",rf"\b{info['name']}\b"]
    all_kw+=[rf"\b{kw}\b" for kw in info["keywords"]]
    all_kw+=[rf"\b{kw}\b" for kw in info["broad"]]
    mask=df_n["text"].str.lower().str.contains("|".join(all_kw),
                                                case=False,na=False,regex=True)
    df_n=df_n[mask][["Date","text","_source"]].drop_duplicates()
    df_n=df_n.sort_values("Date").reset_index(drop=True)
    df_n.to_parquet(NC)
else:
    df_n=pd.read_parquet(NC)
    print(f"  ✓ {len(df_n):,} from cache")

if "_source" in df_n.columns:
    print(f"  Sources:\n{df_n['_source'].value_counts().to_string()}")
print(f"  Dates: {df_n['Date'].min().date()} → {df_n['Date'].max().date()}")
print(f"  Unique: {df_n['Date'].nunique()} days | Coverage: {df_n['Date'].nunique()/len(feat)*100:.1f}%")

# ── 5. FINBERT ────────────────────────────────────────────────────────────────
print(f"\n[5/8] FinBERT …")
EC =Path(f"data/emb_{TICKER.lower()}_v4.npy")
SC =Path(f"data/sent_{TICKER.lower()}_v4.npy")
DC =Path(f"data/dates_{TICKER.lower()}_v4.parquet")
EMC=Path(f"data/meta_{TICKER.lower()}_v4.json")

exp_n=len(df_n)
if EC.exists() and EMC.exists():
    sn=json.loads(EMC.read_text()).get("n",-1)
    if sn!=exp_n:
        for p in [EC,SC,DC,EMC]: p.unlink(missing_ok=True)
elif EC.exists():
    for p in [EC,SC,DC]: p.unlink(missing_ok=True)

if EC.exists():
    embeddings=np.load(EC); sentiments=np.load(SC)
    embed_dates=pd.read_parquet(DC)
    print(f"  ✓ {len(embeddings):,} from cache")
else:
    print("  Running FinBERT …")
    tok=AutoTokenizer.from_pretrained(FINBERT_MODEL)
    bm=AutoModel.from_pretrained(FINBERT_MODEL).to(DEVICE)
    sp=pipeline("text-classification",model=FINBERT_MODEL,
                device=0 if torch.cuda.is_available() else -1,
                top_k=None,truncation=True,max_length=512)
    bm.eval()
    texts=df_n["text"].tolist(); embs=[]; sents=[]
    with torch.no_grad():
        for i in tqdm(range(0,len(texts),EMBED_BATCH),desc="  FinBERT"):
            b=texts[i:i+EMBED_BATCH]
            enc=tok(b,padding=True,truncation=True,
                    max_length=512,return_tensors="pt").to(DEVICE)
            out=bm(**enc)
            embs.append(out.last_hidden_state[:,0,:].cpu().numpy())
            for res in sp(b):
                sc_={r["label"]:r["score"] for r in res}
                pos=sc_.get("positive",0.); neg=sc_.get("negative",0.)
                sents.append([pos,neg,sc_.get("neutral",0.)])
    embeddings=np.vstack(embs); sentiments=np.array(sents,dtype=np.float32)
    embed_dates=df_n[["Date"]].copy()
    np.save(EC,embeddings); np.save(SC,sentiments)
    embed_dates.to_parquet(DC)
    EMC.write_text(json.dumps({"n":len(df_n)}))
    del bm,sp
    if torch.cuda.is_available(): torch.cuda.empty_cache()

# ── 6. SENTIMENT ALIGNMENT ────────────────────────────────────────────────────
print(f"\n[6/8] Sentiment alignment …")
sd=pd.DataFrame(sentiments,columns=["pos","neg","neu"])
sd["Date"]=pd.to_datetime(embed_dates["Date"].values)
daily_s=sd.groupby("Date").agg(sent_pos=("pos","mean"),sent_neg=("neg","mean"),
                                 sent_neu=("neu","mean"))
daily_s["sent_compound"]=daily_s["sent_pos"]-daily_s["sent_neg"]
daily_s["sent_strength"]=daily_s[["sent_pos","sent_neg"]].max(axis=1)
nc=df_n.groupby("Date").size().to_frame("news_count")
daily_s=daily_s.join(nc,how="left").fillna(0)

emb_cols=[f"emb_{i}" for i in range(EMBED_DIM)]
ed=pd.DataFrame(embeddings,columns=emb_cols)
ed["Date"]=sd["Date"]
daily_emb=ed.groupby("Date")[emb_cols].mean()

idx=feat.index
sa=daily_s.reindex(idx).fillna(
    {"sent_pos":0.33,"sent_neg":0.33,"sent_neu":0.34,
     "sent_compound":0.0,"sent_strength":0.33,"news_count":0})
ea=daily_emb.reindex(idx).fillna(0.0)
avg_nc=sa["news_count"].rolling(20,min_periods=1).mean()
sa["news_count_norm"]=sa["news_count"]/(avg_nc+1e-9)
sa["news_spike"]=(sa["news_count"]>avg_nc*2).astype(float)
sa["sent_compound_ma3"]=sa["sent_compound"].rolling(3,min_periods=1).mean()
sa["sent_momentum"]=sa["sent_compound"]-sa["sent_compound_ma3"]

print(f"  Sentiment → next-day return correlations:")
for lag in [-2,-1,0,1,2]:
    sh=feat["ret_close"].shift(-lag)
    cm=sa.index.intersection(sh.dropna().index)
    r,p=pearsonr(sa.loc[cm,"sent_compound"].values,sh.loc[cm].values)
    sig="***" if p<0.001 else("**" if p<0.01 else("*" if p<0.05 else "✗"))
    print(f"    lag={lag:+d}  r={r:+.4f}  p={p:.4f}  {sig}")

# Daily news text
daily_text=(df_n.groupby("Date")["text"]
            .apply(lambda x:" | ".join(x.tolist()[:5]))
            .reset_index().rename(columns={"text":"news_headlines"})
            .set_index("Date"))
daily_text.index=pd.to_datetime(daily_text.index)

# Full dataset (with news)
full_df=pd.concat([stock[PRICE_COLS],feat[FULL_FEAT],sa[SENT_FEAT],ea],axis=1).dropna()
idx_f=full_df.index
print(f"\n  Aligned: {full_df.shape}")

# Save human-readable CSV
csv_df=pd.concat([stock.loc[idx_f,PRICE_COLS],feat.loc[idx_f,FULL_FEAT],
                  sa.loc[idx_f,SENT_FEAT],daily_text.reindex(idx_f,method="ffill")],axis=1)
csv_df.index.name="Date"
csv_df.to_csv(f"data/{TICKER.lower()}_with_news.csv")
print(f"  ✓ CSV → data/{TICKER.lower()}_with_news.csv  {csv_df.shape}")

# ── 7. SCALING + PCA + TARGETS ────────────────────────────────────────────────
print(f"\n[7/8] Scaling + split …")
feat_data_full=full_df[FULL_FEAT].values.astype(np.float32)
feat_data_tech=full_df[TECH_ONLY_FEAT].values.astype(np.float32)
emb_data      =full_df[emb_cols].values.astype(np.float32)

n=len(full_df); train_end=int(n*0.70); val_end=int(n*0.85)

# Scalers for full (with news)
fs_full=StandardScaler()
Xf_full_tr=fs_full.fit_transform(feat_data_full[:train_end])
Xf_full_va=fs_full.transform(feat_data_full[train_end:val_end])
Xf_full_te=fs_full.transform(feat_data_full[val_end:])

# Scalers for tech-only
fs_tech=StandardScaler()
Xf_tech_tr=fs_tech.fit_transform(feat_data_tech[:train_end])
Xf_tech_va=fs_tech.transform(feat_data_tech[train_end:val_end])
Xf_tech_te=fs_tech.transform(feat_data_tech[val_end:])

# PCA on embeddings (for Model A only)
emb_sc=StandardScaler()
Xe_tr=emb_sc.fit_transform(emb_data[:train_end])
Xe_va=emb_sc.transform(emb_data[train_end:val_end])
Xe_te=emb_sc.transform(emb_data[val_end:])
pca=PCA(n_components=NEWS_PROJ_DIM,random_state=42)
Xn_tr=pca.fit_transform(Xe_tr).astype(np.float32)
Xn_va=pca.transform(Xe_va).astype(np.float32)
Xn_te=pca.transform(Xe_te).astype(np.float32)
print(f"  PCA variance: {pca.explained_variance_ratio_.sum()*100:.1f}%")

# Model A: full features + news PCA
XA_tr=np.concatenate([Xf_full_tr,Xn_tr],axis=1)
XA_va=np.concatenate([Xf_full_va,Xn_va],axis=1)
XA_te=np.concatenate([Xf_full_te,Xn_te],axis=1)

# Model B: tech-only (no news)
XB_tr=Xf_tech_tr; XB_va=Xf_tech_va; XB_te=Xf_tech_te

# ret_close index in FULL feature set (same position in both)
ret_idx_full=FULL_FEAT.index("ret_close")
ret_idx_tech=TECH_ONLY_FEAT.index("ret_close")
mean_ret_full =fs_full.mean_[ret_idx_full]
scale_ret_full=fs_full.scale_[ret_idx_full]

# Targets from the FULL scaled matrix (same for both models — identical test set)
def make_targets(X_sc, ret_idx, raw_ret):
    N=len(X_sc)-SEQ_LEN-PRED_LEN+1
    y_ret=np.stack([X_sc[i+SEQ_LEN:i+SEQ_LEN+PRED_LEN, ret_idx]
                    for i in range(N)]).astype(np.float32)
    y_dir=(np.stack([raw_ret[i+SEQ_LEN:i+SEQ_LEN+PRED_LEN]
                     for i in range(N)])>0).astype(np.int64)
    return y_ret, y_dir

raw_tr=feat["ret_close"].iloc[:train_end].values
raw_va=feat["ret_close"].iloc[train_end:val_end].values
raw_te=feat["ret_close"].iloc[val_end:].values

yA_tr,ydA_tr=make_targets(XA_tr, ret_idx_full, raw_tr)
yA_va,ydA_va=make_targets(XA_va, ret_idx_full, raw_va)
yA_te,ydA_te=make_targets(XA_te, ret_idx_full, raw_te)

yB_tr,ydB_tr=make_targets(XB_tr, ret_idx_tech, raw_tr)
yB_va,ydB_va=make_targets(XB_va, ret_idx_tech, raw_va)
yB_te,ydB_te=make_targets(XB_te, ret_idx_tech, raw_te)

np.save("data/close_prices_stock.npy",
        stock.loc[idx_f,"Close"].values.astype(np.float32))

print(f"  Train/Val/Test : {len(yA_tr)} / {len(yA_va)} / {len(yA_te)}")
print(f"  Model A (News) : {XA_tr.shape[1]} features = {len(FULL_FEAT)} tech+sent + {NEWS_PROJ_DIM} PCA")
print(f"  Model B (Tech) : {XB_tr.shape[1]} features = {len(TECH_ONLY_FEAT)} tech only")
print(f"  Up-day ratio   : {ydA_tr[:,0].mean()*100:.1f}%")

# ── 8. DATASET ────────────────────────────────────────────────────────────────
class StockDataset(Dataset):
    def __init__(self, X, y_ret, y_dir):
        self.X=torch.tensor(X,    dtype=torch.float32)
        self.y=torch.tensor(y_ret,dtype=torch.float32)
        self.d=torch.tensor(y_dir,dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return self.X[i:i+SEQ_LEN], self.y[i], self.d[i]

def make_loaders(XA, yA, dA):
    tr=DataLoader(StockDataset(XA[0],yA[0],dA[0]),BATCH,shuffle=True,drop_last=True)
    va=DataLoader(StockDataset(XA[1],yA[1],dA[1]),BATCH,shuffle=False)
    te=DataLoader(StockDataset(XA[2],yA[2],dA[2]),BATCH,shuffle=False)
    return tr,va,te

loaders_A=make_loaders((XA_tr,XA_va,XA_te),(yA_tr,yA_va,yA_te),(ydA_tr,ydA_va,ydA_te))
loaders_B=make_loaders((XB_tr,XB_va,XB_te),(yB_tr,yB_va,yB_te),(ydB_tr,ydB_va,ydB_te))

# ── 9. MODEL (DEEPER — 3 LAYERS) ─────────────────────────────────────────────
class DeepBiLSTM(nn.Module):
    """
    3-layer Bidirectional LSTM — deeper than before for better temporal modelling.
    HIDDEN_DIM=96 keeps param count reasonable:
      ~96K for tech-only, ~108K for full features.
    """
    def __init__(self, n_feat, hidden, n_layers, dropout, pred_len, name=""):
        super().__init__()
        self.name=name
        self.lstm=nn.LSTM(n_feat, hidden, n_layers, batch_first=True,
                          dropout=dropout, bidirectional=True)
        flat=hidden*2
        self.norm =nn.LayerNorm(flat)
        self.drop =nn.Dropout(dropout)
        self.shared=nn.Sequential(
            nn.Linear(flat,flat), nn.GELU(),
            nn.Dropout(dropout*0.5),
            nn.Linear(flat,flat//2), nn.GELU(),
            nn.Dropout(dropout*0.5))
        self.reg=nn.Linear(flat//2, pred_len)
        self.cls=nn.Linear(flat//2, pred_len*2)
        self.pred_len=pred_len

    def forward(self, x):
        out,_=self.lstm(x)
        h=self.drop(self.norm(out[:,-1,:]))
        s=self.shared(h)
        reg=self.reg(s)
        cls=self.cls(s).view(-1,self.pred_len,2)
        return reg, cls

def make_model(n_feat, name):
    m=DeepBiLSTM(n_feat,HIDDEN_DIM,N_LAYERS,DROPOUT,PRED_LEN,name).to(DEVICE)
    n=sum(p.numel() for p in m.parameters())
    nw=len(yA_tr)
    print(f"  {name}: {n:,} params  |  param/window = {n//nw}:1")
    return m

print(f"\n[Models] Deeper BiLSTM ({N_LAYERS} layers, HIDDEN={HIDDEN_DIM}) …")
model_A=make_model(N_FEAT_FULL,  f"Model A (News+Tech,  {N_FEAT_FULL} feat)")
model_B=make_model(N_FEAT_TECH,  f"Model B (Tech only,  {N_FEAT_TECH} feat)")

# ── 10. TRAINING (shared function for both models) ────────────────────────────
def train_model(model, loaders, tag):
    tr_dl,va_dl,_=loaders
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WD)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,mode="max",patience=10,factor=0.5,min_lr=1e-6)

    def run(loader, train=True):
        model.train() if train else model.eval()
        tot=rl=cl=0.; all_p=[]; all_t=[]
        with torch.set_grad_enabled(train):
            for x,y_ret,y_dir in loader:
                x,y_ret,y_dir=x.to(DEVICE),y_ret.to(DEVICE),y_dir.to(DEVICE)
                pr,pc=model(x)
                rl_=F.huber_loss(pr,y_ret,delta=1.0)
                cl_=F.cross_entropy(pc.reshape(-1,2),y_dir.reshape(-1))
                loss=0.5*rl_+0.5*cl_
                if train:
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.0)
                    opt.step()
                tot+=loss.item(); rl+=rl_.item(); cl+=cl_.item()
                all_p.extend(pc[:,0].argmax(1).cpu().numpy())
                all_t.extend(y_dir[:,0].cpu().numpy())
        return tot/len(loader),rl/len(loader),cl/len(loader),accuracy_score(all_t,all_p)

    best_acc=-np.inf; wait=0
    hist={"tr":[],"vl":[],"tr_acc":[],"vl_acc":[]}
    t0=time.time()
    print(f"\n  Training {tag} …")

    for ep in range(1,EPOCHS+1):
        tr,trr,trc,tr_acc=run(tr_dl,True)
        vl,vlr,vlc,vl_acc=run(va_dl,False)
        sch.step(vl_acc)
        hist["tr"].append(tr);hist["vl"].append(vl)
        hist["tr_acc"].append(tr_acc);hist["vl_acc"].append(vl_acc)
        mk=""
        if vl_acc>best_acc:
            best_acc=vl_acc; wait=0
            torch.save(model.state_dict(),f"models/best_{TICKER.lower()}_{tag}.pt"); mk=" ✓"
        else:
            wait+=1
        if ep%20==0 or mk:
            print(f"    Ep {ep:03d}  Loss tr={tr:.4f} vl={vl:.4f}  "
                  f"Acc tr={tr_acc*100:.1f}% vl={vl_acc*100:.1f}%{mk}")
        if wait>=PATIENCE:
            print(f"    Early stop ep {ep}  Best val acc={best_acc*100:.1f}%")
            break

    print(f"    Done: best val acc={best_acc*100:.1f}%  {(time.time()-t0)/60:.1f}min")
    return hist, best_acc

hist_A, best_A = train_model(model_A, loaders_A, "A")
hist_B, best_B = train_model(model_B, loaders_B, "B")

# ── 11. EVALUATION (both models on identical test set) ─────────────────────────
print(f"\n[Eval] Comparing A vs B …")

def evaluate(model, loader, tag, mean_ret, scale_ret):
    model.load_state_dict(
        torch.load(f"models/best_{TICKER.lower()}_{tag}.pt",weights_only=True))
    model.eval()
    pred_sc=[]; pred_cls=[]; pred_prob=[]; true_sc=[]; true_dir=[]
    with torch.no_grad():
        for x,y_ret,y_dir in loader:
            pr,pc=model(x.to(DEVICE))
            prob=torch.softmax(pc,dim=-1)[:,:,1]
            pred_sc.append(pr.cpu().numpy())
            pred_cls.append(pc.argmax(-1).cpu().numpy())
            pred_prob.append(prob.cpu().numpy())
            true_sc.append(y_ret.numpy())
            true_dir.append(y_dir.numpy())
    pred_sc  =np.concatenate(pred_sc)
    pred_cls =np.concatenate(pred_cls)
    pred_prob=np.concatenate(pred_prob)
    true_sc  =np.concatenate(true_sc)
    true_dir =np.concatenate(true_dir)

    pred_ret=pred_sc * scale_ret + mean_ret
    true_ret =true_sc* scale_ret + mean_ret

    close_all=np.load("data/close_prices_stock.npy")
    sidx=val_end+SEQ_LEN-1
    spx=close_all[sidx:sidx+len(pred_ret)]

    def integrate(ret,start):
        px=np.zeros_like(ret)
        for h in range(ret.shape[1]):
            base=start if h==0 else px[:,h-1]
            px[:,h]=base*np.exp(ret[:,h])
        return px

    pp=integrate(pred_ret,spx); tp=integrate(true_ret,spx)
    np_=spx[:,None].repeat(PRED_LEN,axis=1)

    # Confidence-filtered strategy (not always long)
    p1  =pred_prob[:,0]   # P(up) step 1
    pos =np.where(p1>TRADE_THRESHOLD,1,np.where(p1<(1-TRADE_THRESHOLD),-1,0))
    sr  =np.where(pos==1,true_ret[:,0],np.where(pos==-1,-true_ret[:,0],0.))
    cum_s=(1+sr).cumprod()
    cum_h=(1+true_ret[:,0]).cumprod()
    sharpe_s=sr.mean()/(sr.std()+1e-10)*np.sqrt(252) if sr.std()>0 else 0
    sharpe_h=true_ret[:,0].mean()/(true_ret[:,0].std()+1e-10)*np.sqrt(252)
    win_rate=(sr[pos!=0]>0).mean()*100 if (pos!=0).sum()>0 else 0.
    n_trades=int((pos!=0).sum())
    dir1=(pred_cls[:,0]==true_dir[:,0]).mean()*100
    r1,_=pearsonr(true_ret[:,0],pred_ret[:,0])
    mae1=mean_absolute_error(tp[:,0],pp[:,0])
    mae_all=mean_absolute_error(tp.flatten(),pp.flatten())
    n_mae=mean_absolute_error(tp.flatten(),np_.flatten())
    mape=np.mean(np.abs((tp.flatten()-pp.flatten())/(np.abs(tp.flatten())+1e-6)))*100

    mae_h=[mean_absolute_error(tp[:,h],pp[:,h]) for h in range(PRED_LEN)]
    nmae_h=[mean_absolute_error(tp[:,h],np_[:,h]) for h in range(PRED_LEN)]
    dir_h=[(pred_cls[:,h]==true_dir[:,h]).mean()*100 for h in range(PRED_LEN)]

    return dict(pred_ret=pred_ret,true_ret=true_ret,
                pred_price=pp,true_price=tp,naive_price=np_,
                pred_cls=pred_cls,pred_prob=pred_prob,true_dir=true_dir,
                pos=pos,sr=sr,cum_s=cum_s,cum_h=cum_h,
                sharpe_s=sharpe_s,sharpe_h=sharpe_h,win_rate=win_rate,
                n_trades=n_trades,dir1=dir1,r1=r1,
                mae1=mae1,mae_all=mae_all,n_mae=n_mae,mape=mape,
                mae_h=mae_h,nmae_h=nmae_h,dir_h=dir_h,
                start_px=spx)

resA=evaluate(model_A,loaders_A[2],"A",mean_ret_full,scale_ret_full)
resB=evaluate(model_B,loaders_B[2],"B",
              fs_tech.mean_[ret_idx_tech],fs_tech.scale_[ret_idx_tech])

# Print comparison table
print("\n" + "="*80)
print(f"{'Metric':<30} {'A (News+Tech)':>18} {'B (Tech only)':>16} {'News Δ':>10}")
print("="*80)
rows=[
    ("MAE 1-step (USD)",      "mae1"),
    ("MAE all horizons (USD)","mae_all"),
    ("MAPE % (all)",          "mape"),
    ("Pearson r (1-step)",    "r1"),
    ("Dir Acc 1-step (%)",    "dir1"),
    ("Sharpe (filtered str)","sharpe_s"),
    ("Win Rate (%)",          "win_rate"),
    ("N trades",              "n_trades"),
]
for label, key in rows:
    va=resA[key]; vb=resB[key]
    if key in ["mae1","mae_all","mape"]:
        delta=vb-va; better="↑ news helps" if delta>0 else "↓ news hurts"
        print(f"{label:<30} {va:>18.4f} {vb:>16.4f} {delta:>+9.4f} {better}")
    elif key in ["r1","dir1","sharpe_s","win_rate"]:
        delta=va-vb; better="↑ news helps" if delta>0 else "↓ news hurts"
        print(f"{label:<30} {va:>18.4f} {vb:>16.4f} {delta:>+9.4f} {better}")
    else:
        print(f"{label:<30} {va:>18} {vb:>16}")
print("="*80)
print(f"\nVerdict:")
print(f"  Model A best val acc : {best_A*100:.1f}%  (with news)")
print(f"  Model B best val acc : {best_B*100:.1f}%  (tech only)")
print(f"  Dir acc improvement  : {resA['dir1']-resB['dir1']:+.1f}pp from news")
print(f"  MAE improvement      : {(resB['mae1']-resA['mae1'])/resB['mae1']*100:+.1f}% from news")

# ── 12. PLOTS ─────────────────────────────────────────────────────────────────
print("\n[Plots] …")
plt.style.use("seaborn-v0_8-darkgrid")
CA={"true":"#1565C0","pred":"#E53935","naive":"#757575",
    "train":"#2E7D32","val":"#EF6C00","up":"#43A047","dn":"#C62828"}
CB={"pred":"#7B1FA2","train":"#1565C0","val":"#F57C00"}

close_all=np.load("data/close_prices_stock.npy")
test_dates=stock.index[val_end+SEQ_LEN-1 : val_end+SEQ_LEN-1+len(resA["pred_price"])]

# ── Plot 1: Actual vs Predicted — A and B side by side ────────────────────────
fig,axes=plt.subplots(2,2,figsize=(18,10),height_ratios=[3,1],sharey="row")
fig.suptitle(f"{TICKER} — News vs No-News LSTM Comparison",fontsize=14,fontweight="bold")

for col,(res,label,c) in enumerate([(resA,"Model A: News+Tech",CA["pred"]),
                                     (resB,"Model B: Tech Only",CB["pred"])]):
    ax=axes[0,col]
    ax.plot(test_dates,res["true_price"][:,0],color=CA["true"],lw=1.8,
            label="Actual Close",zorder=3)
    ax.plot(test_dates,res["pred_price"][:,0],color=c,lw=1.4,alpha=0.85,
            label=f"Predicted  MAPE={res['mape']:.2f}%",zorder=4)
    ax.fill_between(test_dates,res["true_price"][:,0],res["pred_price"][:,0],
                    where=(res["pred_price"][:,0]>=res["true_price"][:,0]),
                    alpha=0.12,color=c)
    ax.fill_between(test_dates,res["true_price"][:,0],res["pred_price"][:,0],
                    where=(res["pred_price"][:,0]< res["true_price"][:,0]),
                    alpha=0.12,color=CA["true"])
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.xaxis.get_majorticklabels(),rotation=30,ha="right")
    ax.set_title(label,fontweight="bold",fontsize=11)
    ax.legend(loc="upper left",fontsize=8)
    ax.text(0.99,0.05,
            f"MAE={res['mae1']:.2f}  Dir={res['dir1']:.1f}%\n"
            f"Sharpe={res['sharpe_s']:.2f}  r={res['r1']:.3f}",
            transform=ax.transAxes,fontsize=8,ha="right",
            bbox=dict(boxstyle="round",fc="white",alpha=0.85))
    if col==0: ax.set_ylabel("Price (USD)")

    ax2=axes[1,col]
    err=res["pred_price"][:,0]-res["true_price"][:,0]
    ax2.bar(test_dates,err,color=np.where(err>=0,c,CA["true"]),alpha=0.7,width=1.5)
    ax2.axhline(0,color="black",lw=0.8,ls="--")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax2.xaxis.get_majorticklabels(),rotation=30,ha="right")
    if col==0: ax2.set_ylabel("Error (USD)")

fig.tight_layout()
fig.savefig(f"plots/{TICKER.lower()}_cmp_01_price.png",dpi=150,bbox_inches="tight")
plt.close(); print(f"  {TICKER.lower()}_cmp_01_price.png")

# ── Plot 2: MAE by horizon comparison ─────────────────────────────────────────
fig,axes=plt.subplots(1,2,figsize=(16,6))
x=np.arange(1,PRED_LEN+1); w=0.25
ax=axes[0]
ax.bar(x-w,  resA["mae_h"],  w,color=CA["pred"],label="A: News+Tech",alpha=0.85)
ax.bar(x,    resB["mae_h"],  w,color=CB["pred"],label="B: Tech only", alpha=0.85)
ax.bar(x+w,  resA["nmae_h"],w,color=CA["naive"],label="Naive",         alpha=0.70)
for h in range(PRED_LEN):
    delta=resB["mae_h"][h]-resA["mae_h"][h]
    ax.text(h+1-w/2,max(resA["mae_h"][h],resB["mae_h"][h])+0.05,
            f"{delta:+.2f}",ha="center",fontsize=6,
            color=CA["up"] if delta>0 else CA["dn"])
ax.set_xlabel("Horizon (days)"); ax.set_ylabel("MAE (USD)")
ax.set_title(f"{TICKER} — MAE by Horizon\n(+value above bar = news reduces error)",
             fontweight="bold")
ax.set_xticks(x); ax.legend(fontsize=8)

ax=axes[1]
ax.plot(x,resA["dir_h"],color=CA["pred"],lw=2,marker="o",ms=6,label="A: News+Tech")
ax.plot(x,resB["dir_h"],color=CB["pred"],lw=2,marker="s",ms=6,label="B: Tech only")
ax.axhline(50,color="black",ls="--",lw=1.5,label="Random (50%)")
ax.fill_between(x,resA["dir_h"],resB["dir_h"],
                where=np.array(resA["dir_h"])>np.array(resB["dir_h"]),
                alpha=0.15,color=CA["up"],label="News helps direction")
ax.fill_between(x,resA["dir_h"],resB["dir_h"],
                where=np.array(resA["dir_h"])<=np.array(resB["dir_h"]),
                alpha=0.15,color=CA["dn"],label="Tech-only better")
ax.set_ylim(35,80); ax.set_xlabel("Horizon (days)"); ax.set_ylabel("Dir. Accuracy (%)")
ax.set_xticks(x)
ax.set_title(f"{TICKER} — Directional Accuracy by Horizon",fontweight="bold")
ax.legend(fontsize=8)
fig.suptitle(f"{TICKER} — News Effect on Forecast Horizon",fontsize=13,fontweight="bold")
fig.tight_layout()
fig.savefig(f"plots/{TICKER.lower()}_cmp_02_horizon.png",dpi=150,bbox_inches="tight")
plt.close(); print(f"  {TICKER.lower()}_cmp_02_horizon.png")

# ── Plot 3: PnL comparison ────────────────────────────────────────────────────
fig,axes=plt.subplots(1,2,figsize=(16,6))
ax=axes[0]
ax.plot(test_dates,(resA["cum_s"]-1)*100,color=CA["pred"],lw=2,
        label=f"A: News+Tech  Sharpe={resA['sharpe_s']:.2f}")
ax.plot(test_dates,(resB["cum_s"]-1)*100,color=CB["pred"],lw=2,
        label=f"B: Tech only  Sharpe={resB['sharpe_s']:.2f}")
ax.plot(test_dates,(resA["cum_h"]-1)*100,color=CA["naive"],lw=1.5,ls="--",
        label=f"Buy & Hold  Sharpe={resA['sharpe_h']:.2f}")
ax.axhline(0,color="black",lw=0.5,ls="--")
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.setp(ax.xaxis.get_majorticklabels(),rotation=30,ha="right")
ax.set_ylabel("Cumulative Return (%)"); ax.legend(fontsize=9)
ax.set_title(f"{TICKER} — Strategy PnL (threshold={TRADE_THRESHOLD})",fontweight="bold")

ax=axes[1]
# Accuracy curves during training
ep_A=range(1,len(hist_A["vl_acc"])+1)
ep_B=range(1,len(hist_B["vl_acc"])+1)
ax.plot(ep_A,[a*100 for a in hist_A["vl_acc"]],color=CA["pred"],lw=2,
        label=f"A: News+Tech  best={best_A*100:.1f}%")
ax.plot(ep_B,[a*100 for a in hist_B["vl_acc"]],color=CB["pred"],lw=2,
        label=f"B: Tech only  best={best_B*100:.1f}%")
ax.axhline(50,color="black",ls="--",lw=1.2,label="Random (50%)")
ax.axhline(55,color="green",ls=":",lw=1,alpha=0.7,label="Target (55%)")
ax.set_xlabel("Epoch"); ax.set_ylabel("Val Directional Accuracy (%)")
ax.set_title(f"{TICKER} — Val Accuracy During Training",fontweight="bold")
ax.legend(fontsize=9)
fig.suptitle(f"{TICKER} — Trading PnL & Training Accuracy",fontsize=13,fontweight="bold")
fig.tight_layout()
fig.savefig(f"plots/{TICKER.lower()}_cmp_03_pnl_acc.png",dpi=150,bbox_inches="tight")
plt.close(); print(f"  {TICKER.lower()}_cmp_03_pnl_acc.png")

# ── Plot 4: Summary bar chart — key metrics ───────────────────────────────────
metrics_compare = {
    "MAE 1-step\n(USD, lower=better)":(-resA["mae1"],-resB["mae1"]),
    "Dir Acc\n1-step (%)":            (resA["dir1"], resB["dir1"]),
    "Pearson r\n(×100)":              (resA["r1"]*100,resB["r1"]*100),
    "Sharpe\nRatio":                  (resA["sharpe_s"],resB["sharpe_s"]),
    "Win Rate\n(%)":                  (resA["win_rate"],resB["win_rate"]),
}
fig,ax=plt.subplots(figsize=(12,6))
labels=list(metrics_compare.keys())
vals_A=[v[0] for v in metrics_compare.values()]
vals_B=[v[1] for v in metrics_compare.values()]
x_=np.arange(len(labels)); w_=0.35
bars_A=ax.bar(x_-w_/2,vals_A,w_,color=CA["pred"],alpha=0.85,label="A: News+Tech")
bars_B=ax.bar(x_+w_/2,vals_B,w_,color=CB["pred"],alpha=0.85,label="B: Tech only")
ax.axhline(0,color="black",lw=0.8)
ax.set_xticks(x_); ax.set_xticklabels(labels,fontsize=9)
ax.set_title(f"{TICKER} — Model Comparison: News vs No-News\n"
             f"(MAE shown as negative so higher bar = lower error = better)",
             fontsize=12,fontweight="bold")
ax.legend(fontsize=10)
for bar in bars_A:
    h=bar.get_height()
    ax.text(bar.get_x()+bar.get_width()/2,h+0.1*abs(h),f"{h:.2f}",
            ha="center",fontsize=8)
for bar in bars_B:
    h=bar.get_height()
    ax.text(bar.get_x()+bar.get_width()/2,h+0.1*abs(h),f"{h:.2f}",
            ha="center",fontsize=8)
fig.tight_layout()
fig.savefig(f"plots/{TICKER.lower()}_cmp_04_summary.png",dpi=150,bbox_inches="tight")
plt.close(); print(f"  {TICKER.lower()}_cmp_04_summary.png")

# ── Plot 5: Fan charts side by side ──────────────────────────────────────────
fig,axes=plt.subplots(1,2,figsize=(18,6))
fig.suptitle(f"{TICKER} — {PRED_LEN}-Day Forecast Fan Comparison",
             fontsize=13,fontweight="bold")
for col,(res,label,c) in enumerate([(resA,"A: News+Tech",CA["pred"]),
                                     (resB,"B: Tech only",CB["pred"])]):
    ax=axes[col]
    ax.set_title(label,fontweight="bold")
    N_SHOW=min(80,len(res["pred_price"])); is_=len(res["pred_price"])-N_SHOW
    ax.plot(test_dates[is_:is_+N_SHOW],res["true_price"][is_:,0],
            color=CA["true"],lw=2,label="Actual",zorder=5)
    for i in range(0,N_SHOW,4):
        w_i=is_+i
        if w_i>=len(res["pred_price"]): break
        wd=pd.bdate_range(test_dates[w_i],periods=PRED_LEN)
        ax.plot(wd,res["pred_price"][w_i,:],color=c,lw=1,
                alpha=0.10+0.015*(i/N_SHOW))
    ax.plot([],[],color=c,lw=1.5,alpha=0.6,label=f"{PRED_LEN}-step forecast")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    plt.setp(ax.xaxis.get_majorticklabels(),rotation=30,ha="right")
    ax.set_ylabel("Price (USD)"); ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(f"plots/{TICKER.lower()}_cmp_05_fan.png",dpi=150,bbox_inches="tight")
plt.close(); print(f"  {TICKER.lower()}_cmp_05_fan.png")

# ── Plot 6: Sentiment over time ───────────────────────────────────────────────
fig,axes=plt.subplots(3,1,figsize=(16,10),sharex=True)
axes[0].plot(stock.loc[feat.index,"Close"].index,
             stock.loc[feat.index,"Close"].values,color=CA["true"],lw=1.5)
axes[0].set_ylabel(f"{TICKER} Close (USD)")
axes[0].set_title(f"{TICKER} Price",fontweight="bold")
axes[1].bar(sa.index,sa["sent_compound"],
            color=np.where(sa["sent_compound"]>0,CA["up"],CA["dn"]),alpha=0.5,width=1)
axes[1].plot(sa.index,sa["sent_compound"].rolling(10).mean(),
             color="black",lw=1.5,label="10-day MA")
axes[1].axhline(0,color="black",lw=0.5,ls="--")
axes[1].set_ylabel("Net Sentiment"); axes[1].legend()
axes[1].set_title(f"FinBERT Sentiment — {len(df_n):,} {TICKER} articles",
                  fontweight="bold")
axes[2].bar(sa.index,sa["news_count"],color=CA["pred"],alpha=0.6,width=1)
avg_nc_f=sa["news_count"].rolling(20,min_periods=1).mean()
axes[2].plot(sa.index,avg_nc_f*2,color="black",lw=1,ls="--",label="2× avg (spike)")
axes[2].set_ylabel("Article Count"); axes[2].legend()
axes[2].set_title("Daily News Volume",fontweight="bold")
axes[2].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.setp(axes[2].xaxis.get_majorticklabels(),rotation=30,ha="right")
fig.suptitle(f"{TICKER} — Price + Sentiment + News Volume",fontsize=13,fontweight="bold")
fig.tight_layout()
fig.savefig(f"plots/{TICKER.lower()}_cmp_06_sentiment.png",dpi=150,bbox_inches="tight")
plt.close(); print(f"  {TICKER.lower()}_cmp_06_sentiment.png")

# Save comparison metrics
json.dump({"ticker":TICKER,"model_A":{"features":"News+Tech","n_feat":N_FEAT_FULL,
           "dir_acc":float(resA["dir1"]),"mae_1step":float(resA["mae1"]),
           "sharpe":float(resA["sharpe_s"]),"pearson_r":float(resA["r1"]),
           "best_val_acc":float(best_A)},
           "model_B":{"features":"Tech only","n_feat":N_FEAT_TECH,
           "dir_acc":float(resB["dir1"]),"mae_1step":float(resB["mae1"]),
           "sharpe":float(resB["sharpe_s"]),"pearson_r":float(resB["r1"]),
           "best_val_acc":float(best_B)},
           "news_effect":{"dir_acc_delta":float(resA["dir1"]-resB["dir1"]),
           "mae_delta_pct":float((resB["mae1"]-resA["mae1"])/resB["mae1"]*100)}},
          open(f"models/comparison_{TICKER.lower()}.json","w"),indent=2)

print(f"\n✓ Comparison complete!  {TICKER}")
print(f"  Model A (News+Tech) : dir={resA['dir1']:.1f}%  MAE={resA['mae1']:.2f}  Sharpe={resA['sharpe_s']:.2f}")
print(f"  Model B (Tech only) : dir={resB['dir1']:.1f}%  MAE={resB['mae1']:.2f}  Sharpe={resB['sharpe_s']:.2f}")
print(f"  News effect on dir  : {resA['dir1']-resB['dir1']:+.1f}pp")
print(f"  News effect on MAE  : {(resB['mae1']-resA['mae1'])/resB['mae1']*100:+.1f}%")
print(f"  CSV   → data/{TICKER.lower()}_with_news.csv")
print(f"  Plots → plots/{TICKER.lower()}_cmp_01 … _06  (6 plots)")