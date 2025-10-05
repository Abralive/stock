import yfinance as yf
import pandas as pd
import numpy as np

# -------------------------------
# Step 1: 下載資料（單層欄位）
# -------------------------------
ticker = "2330.TW"

df = yf.download(ticker, start="2016-01-01", end="2025-12-31", progress=False)

# 有些新版 yfinance 回傳 MultiIndex，這裡壓平成單層
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

print("✅ Columns:", df.columns.tolist())

df = df.reset_index()

# 統一欄位命名
df = df.rename(columns={
    'Date': 'date',
    'Open': 'O',
    'High': 'H',
    'Low': 'L',
    'Close': 'C',
    'Adj Close': 'AdjC',
    'Volume': 'V'
})

# -------------------------------
# Step 2: 建立 K 線特徵
# -------------------------------
df['upper_shadow'] = (df['H'] - np.maximum(df['O'], df['C'])) / df['C'] * 100
df['lower_shadow'] = (np.minimum(df['O'], df['C']) - df['L']) / df['C'] * 100
df['body'] = (df['C'] - df['O']) / df['C'] * 100
df['open_type'] = (df['O'] - df['C'].shift(1)) / df['C'].shift(1) * 100
df['close_type'] = (df['C'] - df['C'].shift(1)) / df['C'].shift(1) * 100
df['vol_ratio'] = (df['V'] - df['V'].rolling(5).mean()) / df['V']
df['trend_5'] = (df['C'].shift(2) - df['C'].shift(7)) / df['C'].shift(7)

# -------------------------------
# Step 3: 標記漲跌 (3天後 ±5%)
# -------------------------------
df['future_3d'] = df['C'].shift(-3)
df['future_change'] = (df['future_3d'] - df['C']) / df['C'] * 100
df['label'] = df['future_change'].apply(lambda x: 1 if x > 5 else (-1 if x < -5 else 0))

# 清除 NA
df = df.dropna().reset_index(drop=True)

# -------------------------------
# Step 4: 分割訓練 / 測試資料
# -------------------------------
train_df = df[df['date'] < '2025-01-01']
test_df = df[df['date'] >= '2025-01-01']

print("📘 訓練資料筆數:", len(train_df))
print("📗 測試資料筆數:", len(test_df))
print(df[['date', 'C', 'future_3d', 'future_change', 'label']].tail(10))

# -------------------------------
# Step 5: 儲存完整特徵資料
# -------------------------------
train_df.to_csv("train_kline_features.csv", index=False, encoding="utf-8-sig")
test_df.to_csv("test_kline_features.csv", index=False, encoding="utf-8-sig")
print("✅ 已完成資料分割與特徵生成，含 label。")
