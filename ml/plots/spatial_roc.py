# ml/plot_all_roc.py
import os, json, joblib, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt
from sqlalchemy import create_engine
from sklearn.metrics import roc_curve, auc, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

DB_URL = "sqlite:///data/citibike.db"

# -------------------- utils --------------------
def choose_threshold(y, start_pct=75, min_floor=5.0, fallbacks=(70, 65, 60, 55, 50, 40, 30)):
    """retorna (thr, y_bin, pct_usado) garantindo 2 classes"""
    def to_bin(y_, thr_): return (y_ >= thr_).astype(int)

    thr = max(np.percentile(y, start_pct), min_floor)
    yb = to_bin(y, thr)
    if len(np.unique(yb)) == 2:
        return thr, yb, start_pct

    for p in fallbacks:
        thr = max(np.percentile(y, p), min_floor)
        yb = to_bin(y, thr)
        if len(np.unique(yb)) == 2:
            return thr, yb, p

    thr = max(np.percentile(y, 50), min_floor)
    yb = to_bin(y, thr)
    return thr, yb, 50

def plot_roc(ax, y_true_bin, y_score, label):
    fpr, tpr, _ = roc_curve(y_true_bin, y_score)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC={roc_auc:.3f})")
    return roc_auc

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1,lon1,lat2,lon2])
    dlat = lat2 - lat1; dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371.0 * c

# -------------------- temporal --------------------
def temporal_curve(ax, engine, pct):
    try:
        df = pd.read_sql("SELECT started_at FROM trips", engine, parse_dates=["started_at"])
        if df.empty:
            ax.text(0.5, 0.5, "sem dados", ha="center"); return
        # série diária
        s = df.set_index("started_at").resample("D").size().to_frame("count")
        s["lag_1"] = s["count"].shift(1)
        s["lag_7"] = s["count"].shift(7)
        s = s.dropna()
        if len(s) < 30:
            ax.text(0.5, 0.5, "poucos dados", ha="center"); return
        X = s[["lag_1","lag_7"]].values
        y = s["count"].values
        # split temporal (sem shuffle)
        n = len(s)
        split = int(n*0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        # RF simples p/ obter y_pred
        m = RandomForestRegressor(n_estimators=300, random_state=42)
        m.fit(X_train, y_train)
        y_pred = m.predict(X_test)

        thr, yb, used = choose_threshold(y_test, start_pct=pct)
        if len(np.unique(yb)) < 2:
            ax.text(0.5, 0.5, "classe única", ha="center"); return
        auc_val = plot_roc(ax, yb, y_pred, f"RF (P{used})")
        ax.plot([0,1],[0,1],"--",color="gray")
        ax.set_title("Temporal (alta demanda vs baixa)")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.legend(loc="lower right"); ax.grid(True)
    except Exception as e:
        ax.text(0.5, 0.5, f"erro: {e}", ha="center")

# -------------------- duração --------------------
def duration_curve(ax, engine, pct):
    try:
        q = """
        SELECT duration_sec,
               start_lat, start_lng, end_lat, end_lng,
               hour, dow, is_weekend, rideable_type, member_casual
        FROM trips
        WHERE duration_sec BETWEEN 60 AND 7200
        """
        df = pd.read_sql(q, engine)
        if df.empty:
            ax.text(0.5, 0.5, "sem dados", ha="center"); return

        df["distance_km"] = haversine_km(df["start_lat"],df["start_lng"],df["end_lat"],df["end_lng"]).fillna(0)
        df = pd.get_dummies(df, columns=["rideable_type","member_casual"], drop_first=False)

        feature_cols = ["hour","dow","is_weekend","distance_km"] + \
            [c for c in df.columns if c.startswith("rideable_type_") or c.startswith("member_casual_")]
        X = df[feature_cols].values
        y = df["duration_sec"].values

        # split
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

        ax.plot([0,1],[0,1],"--",color="gray")
        ax.set_title("Duração (longa vs curta)")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.grid(True)

        plotted = False

        # RF
        try:
            rf = joblib.load("ml/models/duration_rf.pkl")
            pred = rf.predict(Xte)
            thr, yb, used = choose_threshold(yte, start_pct=pct, min_floor=300)  # 5 min como piso
            if len(np.unique(yb)) == 2:
                plot_roc(ax, yb, pred, f"RF (P{used})"); plotted = True
        except Exception as e:
            ax.text(0.5, 0.9, f"RF indisponível: {e}", ha="center", va="center", transform=ax.transAxes, fontsize=8)

        # XGB
        try:
            xgb = joblib.load("ml/models/duration_xgb.pkl")
            pred = xgb.predict(Xte)
            thr, yb, used = choose_threshold(yte, start_pct=pct, min_floor=300)
            if len(np.unique(yb)) == 2:
                plot_roc(ax, yb, pred, f"XGB (P{used})"); plotted = True
        except Exception as e:
            ax.text(0.5, 0.85, f"XGB indisponível: {e}", ha="center", va="center", transform=ax.transAxes, fontsize=8)

        if not plotted:
            ax.text(0.5, 0.5, "sem curvas (modelos ausentes ou classe única)", ha="center")
        else:
            ax.legend(loc="lower right")
    except Exception as e:
        ax.text(0.5, 0.5, f"erro: {e}", ha="center")

# -------------------- espacial --------------------
def spatial_curve(ax, engine, pct):
    try:
        df = pd.read_sql("""
            SELECT d.station_id, d.hour, d.dow, d.month, d.is_weekend, d.is_holiday_us,
                   d.trip_count, s.station_mean
            FROM station_hour_demand d
            LEFT JOIN station_stats s ON s.station_id = d.station_id
        """, engine)
        if df.empty:
            ax.text(0.5, 0.5, "sem dados", ha="center"); return
        y = df["trip_count"].values

        ax.plot([0,1],[0,1],"--",color="gray")
        ax.set_title("Espacial (alta vs baixa demanda)")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.grid(True)

        plotted = False

        # CatBoost
        try:
            from catboost import CatBoostRegressor, Pool
            cat_path = "ml/models/spatial_catboost.cbm"
            if os.path.exists(cat_path):
                feature_cols_cb = ["station_id","hour","dow","month","is_weekend","is_holiday_us","station_mean"]
                X_cb = df[feature_cols_cb].copy()
                model_cb = CatBoostRegressor()
                model_cb.load_model(cat_path)
                pool = Pool(X_cb, cat_features=[0])
                pred_cb = model_cb.predict(pool)
                thr, yb, used = choose_threshold(y, start_pct=pct, min_floor=5.0)
                if len(np.unique(yb)) == 2:
                    plot_roc(ax, yb, pred_cb, f"CatBoost (P{used})"); plotted = True
        except Exception as e:
            ax.text(0.5, 0.9, f"CatBoost indisponível: {e}", ha="center", va="center", transform=ax.transAxes, fontsize=8)

        # RF (factorize)
        try:
            # tenta meta nova
            meta_path = "ml/feature_meta/spatial_meta.json"
            model_path = "ml/models/spatial_rf.pkl"
            if not os.path.exists(model_path) and os.path.exists("ml/models/spatial.pkl"):
                model_path = "ml/models/spatial.pkl"
            if os.path.exists(model_path):
                df_rf = df.copy()
                station_uniques = None
                if os.path.exists(meta_path):
                    meta = json.load(open(meta_path, "r", encoding="utf-8"))
                    station_uniques = meta.get("station_uniques")
                    feature_cols = meta.get("feature_cols")

                if station_uniques:
                    idx_map = {sid: i for i, sid in enumerate(station_uniques)}
                    df_rf["station_idx"] = df_rf["station_id"].map(idx_map).fillna(0).astype(int)
                else:
                    df_rf["station_idx"], _ = pd.factorize(df_rf["station_id"], sort=True)

                base_cols = ["station_idx","hour","dow","month","is_weekend","is_holiday_us","station_mean"]
                if not feature_cols: feature_cols = base_cols
                for c in feature_cols:
                    if c not in df_rf.columns: df_rf[c] = 0

                X_rf = df_rf[feature_cols].astype(float).values
                model_rf = joblib.load(model_path)
                pred_rf = model_rf.predict(X_rf)

                thr, yb, used = choose_threshold(y, start_pct=pct, min_floor=5.0)
                if len(np.unique(yb)) == 2:
                    plot_roc(ax, yb, pred_rf, f"RF (P{used})"); plotted = True
        except Exception as e:
            ax.text(0.5, 0.85, f"RF indisponível: {e}", ha="center", va="center", transform=ax.transAxes, fontsize=8)

        if not plotted:
            ax.text(0.5, 0.5, "sem curvas (modelos ausentes ou classe única)", ha="center")
        else:
            ax.legend(loc="lower right")
    except Exception as e:
        ax.text(0.5, 0.5, f"erro: {e}", ha="center")

# -------------------- main --------------------
def main():
    parser = argparse.ArgumentParser(description="Plota ROC para todos os modelos (pseudo-binarizado).")
    parser.add_argument("--db", default=DB_URL)
    parser.add_argument("--pct", type=int, default=75, help="percentil-alvo para classe positiva (default=75)")
    parser.add_argument("--save", default="outputs/roc_all.png", help="caminho do PNG de saída")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save), exist_ok=True)
    engine = create_engine(args.db)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    temporal_curve(axes[0], engine, args.pct)
    duration_curve(axes[1], engine, args.pct)
    spatial_curve(axes[2], engine, args.pct)

    plt.tight_layout()
    plt.savefig(args.save, dpi=150)
    print(f"✅ ROC (tudo) salva em: {args.save}")

if __name__ == "__main__":
    main()
