# ============================================================
# v2.py — K線型態特徵分析與相似度篩選 (最終穩定版)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# 資料清理函式
# ============================================================
def clean_data(df):
    """移除 NaN / 無窮大，並重置索引"""
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna().reset_index(drop=True)
    return df


# ============================================================
# Step 0: 建立看漲 / 看跌樣本
# ============================================================
def find_patterns(df, ticker):
    features = ['upper_shadow', 'lower_shadow', 'body',
                'open_type', 'close_type', 'vol_ratio', 'trend_5']

    # 安全檢查
    for f in features + ['label', 'C']:
        if f not in df.columns:
            raise KeyError(f"❌ 缺少必要欄位: {f}")

    # 避免除權息異常樣本
    df = df[df['C'].pct_change().abs() < 0.2]

    up = df[df['label'] == 1][features].reset_index(drop=True)
    down = df[df['label'] == -1][features].reset_index(drop=True)

    up.to_csv(f"{ticker}_bullish_patterns.csv", index=False, encoding="utf-8-sig")
    down.to_csv(f"{ticker}_bearish_patterns.csv", index=False, encoding="utf-8-sig")

    print(f"📈 {ticker}: 看漲樣本={len(up)}, 看跌樣本={len(down)}")
    return up, down


# ============================================================
# Step 1: 相似度比對
# ============================================================
def pattern_similarity(p1: np.ndarray, p2: np.ndarray, method='cosine'):
    if method == 'cosine':
        return cosine_similarity(p1.reshape(1, -1), p2.reshape(1, -1))[0][0]
    elif method == 'correlation':
        return np.corrcoef(p1, p2)[0, 1]
    else:
        raise ValueError("❌ method must be 'cosine' or 'correlation'")


# ============================================================
# Step 2: 高頻 pattern 篩選
# ============================================================
def analyze_patterns(df, patterns_df, label_type, top_k=10, sim_threshold=0.98):
    features = ['upper_shadow', 'lower_shadow', 'body',
                'open_type', 'close_type', 'vol_ratio', 'trend_5']

    # 清理數據
    df = clean_data(df)
    patterns_df = clean_data(patterns_df)

    X = df[features].values
    results = []

    for i, pat in patterns_df.iterrows():
        p = pat.values.astype(float)
        sims = cosine_similarity(X, p.reshape(1, -1)).flatten()
        matched_idx = np.where(sims > sim_threshold)[0]

        if len(matched_idx) > 0:
            matched = df.iloc[matched_idx]
            accuracy = (matched['label'] == label_type).mean()
            avg_gain = matched['future_change'].mean()
            results.append({
                'pattern_id': i,
                'count': len(matched),
                'accuracy': accuracy,
                'avg_gain': avg_gain
            })

    if len(results) == 0:
        print(f"⚠️ 沒有符合門檻的 pattern (label={label_type})")
        return pd.DataFrame()

    res_df = pd.DataFrame(results)
    res_df = res_df.sort_values(by=['accuracy', 'count', 'avg_gain'], ascending=False)
    top = res_df.head(top_k)

    print(f"✅ 找到前 {len(top)} 個高頻 pattern (label={label_type})")
    return top


# ============================================================
# Step 3: 主流程
# ============================================================
if __name__ == "__main__":
    ticker = "2330.TW"

    # Step 1. 讀取資料
    df = pd.read_csv("train_kline_features.csv")
    df = clean_data(df)
    print(f"🧹 清理後資料筆數: {len(df)}")

    # Step 2. 建立樣本
    up, down = find_patterns(df, ticker)

    # Step 3. 分析相似度與篩選
    top_bull = analyze_patterns(df, up, label_type=1, top_k=10, sim_threshold=0.98)
    top_bear = analyze_patterns(df, down, label_type=-1, top_k=10, sim_threshold=0.98)

    # Step 4. 儲存結果
    if len(top_bull) > 0:
        top_bull.to_csv(f"{ticker}_top10_bullish.csv", index=False, encoding="utf-8-sig")
    if len(top_bear) > 0:
        top_bear.to_csv(f"{ticker}_top10_bearish.csv", index=False, encoding="utf-8-sig")

    print("💾 已儲存前10看漲與看跌型態結果。")
