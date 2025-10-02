# ml/plots/feature_importance_and_correlation.py
import os, json, warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
import joblib

import plotly.express as px
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

# libs opcionais
try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

try:
    from catboost import CatBoostRegressor, Pool
except Exception:
    CatBoostRegressor = None
    Pool = None

DB_URL = "sqlite:///data/citibike.db"
engine = create_engine(DB_URL)

MODELS_DIR = Path("ml/models")
OUTDIR = Path("reports/feature_analysis")
OUTDIR.mkdir(parents=True, exist_ok=True)

def save_fig(fig, name):
    html = OUTDIR / f"{name}.html"
    png  = OUTDIR / f"{name}.png"
    fig.write_html(str(html))
    try:
        fig.write_image(str(png))
    except Exception as e:
        print(f"(warn) falha ao salvar PNG {png.name}: {e}")
    print("✓ salvo:", html.name, "e", png.name)

def corr_heatmap(df, cols, title, name, zmin=-1, zmax=1):
    corr = df[cols].corr(method="pearson")
    fig = px.imshow(
        corr, text_auto=True, aspect="auto",
        color_continuous_scale="RdBu_r", origin="lower",
        title=title, zmin=zmin, zmax=zmax
    )
    fig.update_layout(margin=dict(l=10,r=10,t=40,b=10))
    save_fig(fig, name)

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1,lon1,lat2,lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    c = 2*np.arcsin(np.sqrt(a))
    return 6371.0 * c

def bar_importances(imp_series, title, name):
    df_imp = imp_series.sort_values(ascending=True).reset_index()
    df_imp.columns = ["feature", "importance"]
    fig = px.bar(df_imp, x="importance", y="feature", orientation="h", title=title)
    fig.update_layout(margin=dict(l=10,r=10,t=40,b=10))
    save_fig(fig, name)

def summarize_topk(imp_series, k=15):
    s = imp_series.sort_values(ascending=False).head(k)
    return [{ "feature": f, "importance": float(v)} for f,v in s.items()]

# ======================
# 1) DURAÇÃO (regressão)
# ======================
def run_duration(summary):
    print("\n=== Análise: Duração (regressão) ===")
    q = """
    SELECT duration_sec, hour, is_weekend, member_casual, rideable_type
    FROM trips
    WHERE duration_sec BETWEEN 60 AND 14400
    """
    with engine.connect() as con:
        df = pd.read_sql(q, con)

    if df.empty:
        print("Sem dados para duração.")
        summary["duration"] = {"error": "no_data"}
        return

    # features e target
    X = pd.get_dummies(
        df[["hour","is_weekend","member_casual","rideable_type"]]
        .astype({"member_casual":"category","rideable_type":"category"}),
        drop_first=False
    )
    y = df["duration_sec"].astype(float)

    # correlação com alvo (apenas numéricas)
    corr_df = X.copy()
    corr_df["duration_sec"] = y.values
    corr_heatmap(
        corr_df,
        cols=corr_df.columns.tolist(),
        title="Correlação (Pearson) – Duração vs features",
        name="duration_correlation"
    )

    # split
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

    # importância nativa (RF/XGB) se artefatos existirem, senão treina RF baseline rápido
    artifacts = {}
    imp_pref = None

    # XGB
    if XGBRegressor is not None and (MODELS_DIR/"duration_xgb.pkl").exists():
        try:
            xgb = joblib.load(MODELS_DIR/"duration_xgb.pkl")
            fi = pd.Series(xgb.feature_importances_, index=X.columns)
            imp_pref = ("xgb_native", fi)
            artifacts["xgb_loaded"] = True
            print("→ Importância nativa: XGB (duração)")
        except Exception:
            pass

    # RF
    if imp_pref is None and (MODELS_DIR/"duration_rf.pkl").exists():
        try:
            rf = joblib.load(MODELS_DIR/"duration_rf.pkl")
            fi = pd.Series(rf.feature_importances_, index=X.columns)
            imp_pref = ("rf_native", fi)
            artifacts["rf_loaded"] = True
            print("→ Importância nativa: RF (duração)")
        except Exception:
            pass

    # se nada carregou, treina RF rápido
    if imp_pref is None:
        rf = RandomForestRegressor(n_estimators=300, max_depth=15, n_jobs=-1, random_state=42)
        rf.fit(Xtr, ytr)
        fi = pd.Series(rf.feature_importances_, index=X.columns)
        imp_pref = ("rf_trained", fi)
        print("→ Treinei RF baseline para obter importâncias (duração)")

    # gráfico de importâncias nativas
    bar_importances(imp_pref[1], f"Importância de variáveis (Duração) – {imp_pref[0]}", "duration_importances_native")

    # permutation importance (complemento, mais fiel à métrica)
    try:
        if imp_pref[0].startswith("xgb"):
            model_for_perm = xgb
        elif imp_pref[0].startswith("rf"):
            model_for_perm = rf if 'rf' in locals() else joblib.load(MODELS_DIR/"duration_rf.pkl")
        else:
            model_for_perm = rf

        model_for_perm.fit(Xtr, ytr)
        perm = permutation_importance(model_for_perm, Xte, yte, n_repeats=8, random_state=42, n_jobs=-1)
        pi = pd.Series(perm.importances_mean, index=X.columns)
        bar_importances(pi, "Permutation importance (Duração)", "duration_importances_permutation")
    except Exception as e:
        print("(warn) permutation importance falhou em duração:", e)
        pi = None

    # summary
    summary["duration"] = {
        "native_top15": summarize_topk(imp_pref[1]),
        "permutation_top15": summarize_topk(pi) if pi is not None else None
    }

# ======================
# 2) ESPACIAL (regressão)
# ======================
def run_spatial(summary):
    print("\n=== Análise: Espacial (regressão) ===")
    try:
        station_hour = pd.read_sql("SELECT station_id, hour, dow, month, is_weekend, is_holiday_us, count FROM station_hour_demand", engine)
        station_stats = pd.read_sql("SELECT station_id, station_mean FROM station_stats", engine)
    except Exception as e:
        print("Marts espaciais ausentes. Rode pipelines/build_spatial_marts.py")
        summary["spatial"] = {"error":"no_spatial_marts"}
        return

    if station_hour.empty:
        summary["spatial"] = {"error":"empty_spatial_marts"}
        return

    df = station_hour.merge(station_stats, on="station_id", how="left")
    df["station_mean"] = df["station_mean"].fillna(df["count"].mean())
    y = df["count"].astype(float)

    # RF: precisa codificar estação
    X_rf = df.copy()
    X_rf["station_idx"], _ = pd.factorize(X_rf["station_id"], sort=True)
    X_rf = X_rf[["station_idx","hour","dow","month","is_weekend","is_holiday_us","station_mean"]]

    # Correlação (numéricas)
    corr_df = X_rf.copy()
    corr_df["count"] = y.values
    corr_heatmap(
        corr_df,
        cols=corr_df.columns.tolist(),
        title="Correlação (Pearson) – Espacial (count vs features)",
        name="spatial_correlation"
    )

    Xtr, Xte, ytr, yte = train_test_split(X_rf, y, test_size=0.2, random_state=42)

    # Importâncias
    imp_pref = None

    # CatBoost nativo (preferido para categóricas)
    cat_path = MODELS_DIR/"spatial_catboost.cbm"
    if CatBoostRegressor is not None and cat_path.exists():
        try:
            # para catboost usamos features incluindo station_id string
            X_cat = df[["station_id","hour","dow","month","is_weekend","is_holiday_us","station_mean"]]
            Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(X_cat, y, test_size=0.2, random_state=42)
            cat = CatBoostRegressor()
            cat.load_model(str(cat_path))
            pool_tr = Pool(Xc_tr, yc_tr, cat_features=[0])  # station_id como categórica
            pool_te = Pool(Xc_te, yc_te, cat_features=[0])
            cat.fit(Xc_tr, yc_tr, verbose=False)
            fi_vals = cat.get_feature_importance(pool_te)
            fi = pd.Series(fi_vals, index=X_cat.columns)
            imp_pref = ("catboost_native", fi)
            print("→ Importância nativa: CatBoost (espacial)")
        except Exception as e:
            print("(warn) catboost importance falhou:", e)

    # RF nativo
    if imp_pref is None and (MODELS_DIR/"spatial_rf.pkl").exists():
        try:
            rf = joblib.load(MODELS_DIR/"spatial_rf.pkl")
            fi = pd.Series(rf.feature_importances_, index=X_rf.columns)
            imp_pref = ("rf_native", fi)
            print("→ Importância nativa: RF (espacial)")
        except Exception:
            pass

    # Se nada, treina RF
    if imp_pref is None:
        rf = RandomForestRegressor(n_estimators=400, max_depth=18, n_jobs=-1, random_state=42)
        rf.fit(Xtr, ytr)
        fi = pd.Series(rf.feature_importances_, index=X_rf.columns)
        imp_pref = ("rf_trained", fi)
        print("→ Treinei RF baseline para obter importâncias (espacial)")

    # gráfico
    bar_importances(imp_pref[1], f"Importância de variáveis (Espacial) – {imp_pref[0]}", "spatial_importances_native")

    # permutation importance
    try:
        model_for_perm = rf if 'rf' in locals() else RandomForestRegressor(n_estimators=400, max_depth=18, n_jobs=-1, random_state=42).fit(Xtr, ytr)
        perm = permutation_importance(model_for_perm, Xte, yte, n_repeats=8, random_state=42, n_jobs=-1)
        pi = pd.Series(perm.importances_mean, index=X_rf.columns)
        bar_importances(pi, "Permutation importance (Espacial)", "spatial_importances_permutation")
    except Exception as e:
        print("(warn) permutation importance falhou em espacial:", e)
        pi = None

    summary["spatial"] = {
        "native_top15": summarize_topk(imp_pref[1]),
        "permutation_top15": summarize_topk(pi) if pi is not None else None
    }

# ======================
# 3) TEMPORAL (regressão em série agregada)
# ======================
def run_temporal(summary):
    print("\n=== Análise: Temporal (regressão) ===")
    trips = pd.read_sql("SELECT started_at FROM trips", engine, parse_dates=["started_at"])
    if trips.empty:
        summary["temporal"] = {"error":"no_data"}
        print("Sem dados para temporal.")
        return

    s = (
        trips.assign(ts=lambda d: pd.to_datetime(d["started_at"]))
             .set_index("ts").sort_index()
             .resample("D")
             .size().to_frame("count")
    )
    # features simples
    s["lag_1"]  = s["count"].shift(1)
    s["lag_7"]  = s["count"].shift(7)
    s["ma_3"]   = s["count"].rolling(3).mean()
    s["ma_7"]   = s["count"].rolling(7).mean()
    s["dow"]    = s.index.dayofweek
    s["month"]  = s.index.month
    s = s.dropna().copy()

    X = s[["lag_1","lag_7","ma_3","ma_7","dow","month"]]
    y = s["count"]

    # correlação
    corr_df = X.copy()
    corr_df["count"] = y.values
    corr_heatmap(
        corr_df,
        cols=corr_df.columns.tolist(),
        title="Correlação (Pearson) – Temporal (count vs features)",
        name="temporal_correlation"
    )

    # split temporal (sem shuffle)
    split_idx = int(len(X)*0.8)
    Xtr, Xte = X.iloc[:split_idx], X.iloc[split_idx:]
    ytr, yte = y.iloc[:split_idx], y.iloc[split_idx:]

    # carregar modelo salvo
    imp_pref = None
    ts_path = MODELS_DIR/"timeseries_rf.pkl"
    if ts_path.exists():
        try:
            rf = joblib.load(ts_path)
            rf.fit(Xtr, ytr)  # garante compatibilidade
            fi = pd.Series(rf.feature_importances_, index=X.columns)
            imp_pref = ("rf_native", fi)
            print("→ Importância nativa: RF temporal")
        except Exception:
            pass

    # senão, treina RF rápido
    if imp_pref is None:
        rf = RandomForestRegressor(n_estimators=300, max_depth=15, n_jobs=-1, random_state=42)
        rf.fit(Xtr, ytr)
        fi = pd.Series(rf.feature_importances_, index=X.columns)
        imp_pref = ("rf_trained", fi)
        print("→ Treinei RF baseline para obter importâncias (temporal)")

    bar_importances(imp_pref[1], f"Importância de variáveis (Temporal) – {imp_pref[0]}", "temporal_importances_native")

    # permutation importance (mais fiel à métrica)
    try:
        perm = permutation_importance(rf, Xte, yte, n_repeats=8, random_state=42, n_jobs=-1)
        pi = pd.Series(perm.importances_mean, index=X.columns)
        bar_importances(pi, "Permutation importance (Temporal)", "temporal_importances_permutation")
    except Exception as e:
        print("(warn) permutation importance falhou em temporal:", e)
        pi = None

    summary["temporal"] = {
        "native_top15": summarize_topk(imp_pref[1]),
        "permutation_top15": summarize_topk(pi) if pi is not None else None
    }

def main():
    summary = {}
    run_duration(summary)
    run_spatial(summary)
    run_temporal(summary)

    # salva resumo JSON (top importances)
    out_json = OUTDIR / "summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n✓ resumo salvo em", out_json.resolve())

if __name__ == "__main__":
    main()
