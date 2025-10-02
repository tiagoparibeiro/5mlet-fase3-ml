# ml/validate_models.py
import os, json, joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from math import sqrt

DB_PATH = "sqlite:///data/citibike.db"
engine = create_engine(DB_PATH)

def safe_rmse(y_true, y_pred):
    return sqrt(mean_squared_error(y_true, y_pred))

def safe_mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)

# ========================
# 1. Temporal
# ========================
def validate_temporal():
    try:
        df = pd.read_sql("SELECT started_at FROM trips", engine, parse_dates=["started_at"])
        series = df.set_index("started_at").resample("D").size().to_frame("count")
        series["lag_1"] = series["count"].shift(1)
        series["lag_7"] = series["count"].shift(7)
        series = series.dropna()

        X = series[["lag_1", "lag_7"]]
        y = series["count"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        # Modelo baseline simples RF
        from sklearn.ensemble import RandomForestRegressor
        m = RandomForestRegressor(n_estimators=300, random_state=42)
        m.fit(X_train, y_train)
        pred = m.predict(X_test)

        return {
            "rmse": safe_rmse(y_test, pred),
            "mae": safe_mae(y_test, pred),
            "n_test": len(y_test)
        }
    except Exception as e:
        return {"error": str(e)}

# ========================
# 2. Duração (RF + XGB)
# ========================
def validate_duration():
    results = {}
    try:
        df = pd.read_sql("""
            SELECT 
                duration_sec,
                start_lat, start_lng, end_lat, end_lng,
                hour, dow, is_weekend,
                rideable_type, member_casual
            FROM trips
            WHERE duration_sec BETWEEN 60 AND 7200
            LIMIT 200000
        """, engine)

        def haversine_km(lat1, lon1, lat2, lon2):
            lat1, lon1, lat2, lon2 = map(np.radians, [lat1,lon1,lat2,lon2])
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
            c = 2 * np.arcsin(np.sqrt(a))
            return 6371.0 * c

        df["distance_km"] = haversine_km(df["start_lat"], df["start_lng"], df["end_lat"], df["end_lng"]).fillna(0)
        df = pd.get_dummies(df, columns=["rideable_type","member_casual"], drop_first=False)

        feature_cols = [
            "hour", "dow", "is_weekend", "distance_km"
        ] + [c for c in df.columns if c.startswith("rideable_type_") or c.startswith("member_casual_")]

        X = df[feature_cols]
        y = df["duration_sec"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # ---- RF ----
        try:
            rf = joblib.load("ml/models/duration_rf.pkl")
            pred_rf = rf.predict(X_test)
            results["rf"] = {
                "rmse": safe_rmse(y_test, pred_rf),
                "mae": safe_mae(y_test, pred_rf),
                "n_test": len(y_test)
            }
        except Exception as e:
            results["rf"] = {"error": str(e)}

        # ---- XGB ----
        try:
            xgb = joblib.load("ml/models/duration_xgb.pkl")
            pred_xgb = xgb.predict(X_test)
            results["xgb"] = {
                "rmse": safe_rmse(y_test, pred_xgb),
                "mae": safe_mae(y_test, pred_xgb),
                "n_test": len(y_test)
            }
        except Exception as e:
            results["xgb"] = {"error": str(e)}

        return results
    except Exception as e:
        return {"error": str(e)}

# ========================
# 3. Espacial (RF + CatBoost)
# ========================
def validate_spatial():
    results = {}
    try:
        df = pd.read_sql("""
            SELECT d.station_id, d.hour, d.dow, d.month, d.is_weekend, d.is_holiday_us,
                   d.trip_count, s.station_mean
            FROM station_hour_demand d
            LEFT JOIN station_stats s ON s.station_id = d.station_id
        """, engine)

        if df.empty:
            return {"error": "no_spatial_marts"}

        df["station_idx"], _ = pd.factorize(df["station_id"], sort=True)
        X = df[["station_idx","hour","dow","month","is_weekend","is_holiday_us","station_mean"]]
        y = df["trip_count"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # RF
        try:
            rf = joblib.load("ml/models/spatial.pkl")
            pred_rf = rf.predict(X_test)
            results["rf"] = {
                "rmse": safe_rmse(y_test, pred_rf),
                "mae": safe_mae(y_test, pred_rf),
                "n_test": len(y_test)
            }
        except Exception as e:
            results["rf"] = {"error": str(e)}

        # CatBoost (opcional)
        try:
            cat = joblib.load("ml/models/spatial_catboost.pkl")
            pred_cat = cat.predict(X_test)
            results["catboost"] = {
                "rmse": safe_rmse(y_test, pred_cat),
                "mae": safe_mae(y_test, pred_cat),
                "n_test": len(y_test)
            }
        except Exception as e:
            results["catboost"] = {"error": str(e)}

        return results
    except Exception as e:
        return {"error": str(e)}

# ========================
# 4. Clusters
# ========================
def validate_clusters():
    try:
        from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
        df = pd.read_sql("""
            SELECT duration_sec, hour, dow, is_weekend,
                   member_casual, rideable_type,
                   start_lat, start_lng, end_lat, end_lng, month
            FROM trips
            WHERE duration_sec BETWEEN 60 AND 14400
            LIMIT 30000
        """, engine)

        if df.empty:
            return {"error": "no_trips"}

        # Reproduz features de clusterização
        def haversine(lat1, lon1, lat2, lon2):
            lat1, lon1, lat2, lon2 = map(np.radians, [lat1,lon1,lat2,lon2])
            dlat = lat2 - lat1
            dlon = lon2 - lon1
            a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
            return 6371 * 2 * np.arcsin(np.sqrt(a))
        df["distance_km"] = haversine(df["start_lat"],df["start_lng"],df["end_lat"],df["end_lng"])

        df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24)
        df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)
        df = pd.get_dummies(df, columns=["member_casual","rideable_type"], drop_first=False)

        meta = json.load(open("ml/feature_meta/cluster_meta.json"))
        kmeans = joblib.load("ml/models/cluster_kmeans.pkl")
        scaler = joblib.load("ml/models/cluster_scaler.pkl")

        for c in meta["feature_cols"]:
            if c not in df.columns:
                df[c] = 0
        X = df[meta["feature_cols"]].fillna(0).astype(float)
        Xs = scaler.transform(X)
        labels = kmeans.predict(Xs)

        return {
            "silhouette": silhouette_score(Xs, labels),
            "calinski_harabasz": calinski_harabasz_score(Xs, labels),
            "davies_bouldin": davies_bouldin_score(Xs, labels),
            "n_test": len(X)
        }
    except Exception as e:
        return {"error": str(e)}

# ========================
# Execução principal
# ========================
if __name__ == "__main__":
    summary = {
        "temporal": validate_temporal(),
        "duration": validate_duration(),
        "spatial": validate_spatial(),
        "clusters": validate_clusters()
    }
    print("=== Resumo rápido ===")
    for k,v in summary.items():
        print(f"[{k}] -> {v}")
