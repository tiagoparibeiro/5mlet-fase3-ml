from fastapi import FastAPI, Query
from pydantic import BaseModel
import os, json, math
import pandas as pd
import numpy as np
import joblib
from sqlalchemy import create_engine

# ===== Config DB =====
DB_URL = "sqlite:///data/citibike.db"
engine = create_engine(DB_URL)

app = FastAPI(title="Citi Bike 2023 – ML API (RF / XGB / CatBoost / Clusters)")

# ======== Schemas ========
class DurationRequest(BaseModel):
    start_hour: int
    is_weekend: int
    rideable_type: str | None = None  # "classic_bike","electric_bike","docked_bike"

class ClusterRequest(BaseModel):
    duration_sec: float
    hour: int
    dow: int
    is_weekend: int
    member_casual: str | None = None  # "member" ou "casual"
    rideable_type: str | None = None  # "classic_bike", "electric_bike", "docked_bike"
    start_lat: float | None = None
    start_lng: float | None = None
    end_lat: float | None = None
    end_lng: float | None = None

# ======== Utils ========
def _haversine_km(lat1, lon1, lat2, lon2):
    if None in (lat1, lon1, lat2, lon2):
        return 0.0
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1,lon1,lat2,lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2)
    c = 2 * math.asin(math.sqrt(a))
    return 6371.0 * c

def _load_cluster_artifacts():
    if not (os.path.exists("ml/models/cluster_kmeans.pkl") and
            os.path.exists("ml/models/cluster_scaler.pkl") and
            os.path.exists("ml/feature_meta/cluster_meta.json")):
        return None, None, None
    kmeans = joblib.load("ml/models/cluster_kmeans.pkl")
    scaler = joblib.load("ml/models/cluster_scaler.pkl")
    meta = json.load(open("ml/feature_meta/cluster_meta.json"))
    return kmeans, scaler, meta

# ======== Health ========
@app.get("/health")
def health():
    return {"status": "ok"}

# ======== Trips time-series one-step ========
@app.get("/predict/trips")
def predict_trips(freq: str = Query("H", pattern="^(H|D)$"), horizon: int = 24):
    model_path = f"ml/models/trips_{freq}.pkl"
    meta_path = f"ml/feature_meta/trips_{freq}.json"
    if not os.path.exists(model_path):
        return {"error": f"Modelo {model_path} não encontrado. Treine primeiro."}
    model = joblib.load(model_path)
    meta = json.load(open(meta_path))
    feature_cols = meta["feature_cols"]

    with engine.connect() as con:
        df = pd.read_sql("SELECT started_at as ts FROM trips", con, parse_dates=["ts"])
    if df.empty:
        return {"error": "Sem dados na tabela trips."}

    grp = df.set_index("ts").sort_index().resample(freq).size().to_frame("count")
    feat = pd.DataFrame(index=grp.index)
    feat["y"] = grp["count"]
    feat["lag_1"] = feat["y"].shift(1)
    feat["lag_2"] = feat["y"].shift(2)
    feat["lag_24"] = feat["y"].shift(24 if freq=="H" else 1)
    feat["ma_3"] = feat["y"].rolling(3).mean()
    feat["ma_7"] = feat["y"].rolling(7 if freq=="D" else 24).mean()
    feat.dropna(inplace=True)

    last_X = feat[feature_cols].tail(1)
    y_hat = float(model.predict(last_X)[0])
    return {"freq": freq, "one_step_forecast": y_hat}

# ======== Duration: RF vs XGB ========
@app.post("/predict/duration")
def predict_duration(req: DurationRequest, model: str = Query(default="rf", pattern="^(rf|xgb)$")):
    if model == "xgb":
        model_path = "ml/models/duration_xgb.pkl"
        meta_path  = "ml/feature_meta/duration_xgb.json"
    else:
        model_path = "ml/models/duration_rf.pkl"
        meta_path  = "ml/feature_meta/duration.json"

    if not os.path.exists(model_path):
        return {"error": f"Modelo {model} não encontrado. Treine primeiro."}

    m = joblib.load(model_path)
    meta = json.load(open(meta_path))

    # Monta o vetor de features a partir do payload
    X = pd.DataFrame([{
        "start_hour": req.start_hour,          # presente no RF
        "hour": req.start_hour,                # presente no XGB
        "is_weekend": req.is_weekend,
        **{f"rideable_type_{v}": 1 if req.rideable_type==v else 0 for v in meta.get("rideable_types", [])}
    }])

    # Alinha com as colunas esperadas pelo modelo
    for c in meta.get("feature_cols", []):
        if c not in X.columns:
            X[c] = 0
    X = X[meta.get("feature_cols", X.columns.tolist())]

    pred = float(m.predict(X)[0])
    return {"model": model, "predicted_duration_seconds": pred}

# ======== Spatial: RF vs CatBoost ========
@app.get("/predict/station_demand")
def predict_station_demand(hour: int = 8, dow: int = 2, month: int = 6,
                           is_weekend: int = 0, is_holiday_us: int = 0, top_n: int = 50,
                           model: str = Query(default="rf", pattern="^(rf|catboost)$")):
    with engine.connect() as con:
        stations = pd.read_sql("SELECT station_id, lat, lng, name FROM stations", con)
        stats    = pd.read_sql("SELECT station_id, station_mean FROM station_stats", con)

    if stations.empty:
        return {"error":"Stations table empty. Run pipelines/build_spatial_marts.py"}

    df = stations.merge(stats, on="station_id", how="left").fillna({"station_mean":0.0})
    df["hour"] = hour; df["dow"] = dow; df["month"] = month
    df["is_weekend"] = is_weekend; df["is_holiday_us"] = is_holiday_us

    if model == "catboost":
        try:
            from catboost import CatBoostRegressor
        except Exception:
            return {"error":"CatBoost não instalado. Instale catboost no requirements."}
        model_path = "ml/models/spatial_catboost.cbm"
        if not os.path.exists(model_path):
            return {"error":"Treine o modelo CatBoost (python ml/train_spatial_catboost.py)"}
        m = CatBoostRegressor()
        m.load_model(model_path)
        X = df[["station_id","hour","dow","month","is_weekend","is_holiday_us","station_mean"]]
        df["pred_count"] = m.predict(X)
    else:
        model_path = "ml/models/spatial.pkl"
        if not os.path.exists(model_path):
            return {"error":"Treine o modelo RF (python ml/train_spatial.py)"}
        m = joblib.load(model_path)
        df["station_idx"], _ = pd.factorize(df["station_id"], sort=True)
        X = df[["station_idx","hour","dow","month","is_weekend","is_holiday_us","station_mean"]]
        df["pred_count"] = m.predict(X)

    out = df.sort_values("pred_count", ascending=False).head(top_n)
    return out[["station_id","name","lat","lng","pred_count","station_mean"]].to_dict(orient="records")

@app.get("/predict/spatial_map")
def predict_spatial_map(hour: int = 8, dow: int = 2, month: int = 6,
                        is_weekend: int = 0, is_holiday_us: int = 0,
                        model: str = Query(default="rf", pattern="^(rf|catboost)$")):
    with engine.connect() as con:
        stations = pd.read_sql("SELECT station_id, lat, lng, name FROM stations", con)
        stats    = pd.read_sql("SELECT station_id, station_mean FROM station_stats", con)

    if stations.empty:
        return {"type":"FeatureCollection","features":[]}

    df = stations.merge(stats, on="station_id", how="left").fillna({"station_mean":0.0})
    df["hour"] = hour; df["dow"] = dow; df["month"] = month
    df["is_weekend"] = is_weekend; df["is_holiday_us"] = is_holiday_us

    if model == "catboost":
        try:
            from catboost import CatBoostRegressor
        except Exception:
            return {"type":"FeatureCollection","features":[], "error":"CatBoost não instalado"}
        model_path = "ml/models/spatial_catboost.cbm"
        if not os.path.exists(model_path):
            return {"type":"FeatureCollection","features":[], "error":"Treine spatial_catboost"}
        m = CatBoostRegressor(); m.load_model(model_path)
        X = df[["station_id","hour","dow","month","is_weekend","is_holiday_us","station_mean"]]
        df["pred_count"] = m.predict(X)
    else:
        model_path = "ml/models/spatial.pkl"
        if not os.path.exists(model_path):
            return {"type":"FeatureCollection","features":[], "error":"Treine spatial RF"}
        m = joblib.load(model_path)
        df["station_idx"], _ = pd.factorize(df["station_id"], sort=True)
        X = df[["station_idx","hour","dow","month","is_weekend","is_holiday_us","station_mean"]]
        df["pred_count"] = m.predict(X)

    feats = []
    for _, r in df.iterrows():
        if pd.isna(r["lat"]) or pd.isna(r["lng"]): continue
        feats.append({
            "type":"Feature",
            "properties":{
                "station_id": r["station_id"],
                "name": (r.get("name") or ""),
                "pred_count": float(r["pred_count"]),
                "station_mean": float(r.get("station_mean") or 0.0)
            },
            "geometry":{"type":"Point","coordinates":[float(r["lng"]), float(r["lat"])]}
        })
    return {"type":"FeatureCollection","features":feats, "model": model}

# ======== Clusters ========
@app.post("/cluster/predict")
def cluster_predict(req: ClusterRequest):
    kmeans, scaler, meta = _load_cluster_artifacts()
    if kmeans is None:
        return {"error":"Treine os clusters primeiro: python ml/train_clusters.py"}

    feature_cols = meta["feature_cols"]
    hour_sin = np.sin(2*np.pi*req.hour/24.0)
    hour_cos = np.cos(2*np.pi*req.hour/24.0)
    distance_km = _haversine_km(req.start_lat, req.start_lng, req.end_lat, req.end_lng)

    base = {
        "duration_sec": req.duration_sec,
        "distance_km": distance_km,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "dow": req.dow,
        "is_weekend": req.is_weekend,
    }
    # one-hot de categorias se existirem no meta
    for col in feature_cols:
        if col.startswith("member_casual_"):
            val = col.replace("member_casual_","")
            base[col] = 1 if req.member_casual == val else 0
        elif col.startswith("rideable_type_"):
            val = col.replace("rideable_type_","")
            base[col] = 1 if req.rideable_type == val else 0

    X = pd.DataFrame([{c: base.get(c, 0) for c in feature_cols}])
    Xs = scaler.transform(X)
    cid = int(kmeans.predict(Xs)[0])
    lbl_map = meta.get("cluster_label_map", {})
    return {"cluster_id": cid, "cluster_label": lbl_map.get(str(cid), lbl_map.get(cid, str(cid)))}

@app.get("/cluster/summary")
def cluster_summary(sample_size: int = 200000):
    kmeans, scaler, meta = _load_cluster_artifacts()
    if kmeans is None:
        return {"error":"Treine os clusters primeiro: python ml/train_clusters.py"}

    q = """
    SELECT duration_sec, hour, dow, is_weekend, member_casual, rideable_type,
           start_lat, start_lng, end_lat, end_lng, month
    FROM trips
    WHERE duration_sec BETWEEN 60 AND 14400
    """
    with engine.connect() as con:
        df = pd.read_sql(q, con)
    if df.empty:
        return {"error":"Sem dados"}

    if len(df) > sample_size:
        df = df.sample(sample_size, random_state=42)

    def haversine_km_np(s):
        return _haversine_km(s["start_lat"], s["start_lng"], s["end_lat"], s["end_lng"])
    df["distance_km"] = df.apply(haversine_km_np, axis=1)
    df["hour_sin"] = np.sin(2*np.pi*df["hour"]/24)
    df["hour_cos"] = np.cos(2*np.pi*df["hour"]/24)

    cats = []
    for col in ["member_casual","rideable_type"]:
        cats.append(pd.get_dummies(df[col].astype("category"), prefix=col, drop_first=False))
    dfX = pd.concat([df.drop(columns=["member_casual","rideable_type"]), *cats], axis=1)

    feat = meta["feature_cols"]
    for c in feat:
        if c not in dfX.columns: dfX[c] = 0
    X = dfX[feat].fillna(0).astype(float)
    Xs = scaler.transform(X)
    lbl = kmeans.predict(Xs)

    df["cluster_id"] = lbl
    lbl_map = meta.get("cluster_label_map", {})
    df["cluster_label"] = df["cluster_id"].map(lambda c: lbl_map.get(str(int(c)), lbl_map.get(int(c), str(c))))

    prof = df.groupby(["cluster_id","cluster_label"]).agg(
        n=("duration_sec","size"),
        avg_duration=("duration_sec","mean"),
        avg_distance=("distance_km","mean"),
        weekend_rate=("is_weekend","mean"),
        avg_hour=("hour","mean")
    ).reset_index()
    prof["share"] = prof["n"] / prof["n"].sum()

    return {"profiles": prof.to_dict(orient="records"), "total": int(len(df))}
