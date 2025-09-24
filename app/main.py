from fastapi import FastAPI, Query
from pydantic import BaseModel
import os, json
import pandas as pd
import joblib
from sqlalchemy import create_engine

DB_URL = "sqlite:///data/citibike.db"
engine = create_engine(DB_URL)

app = FastAPI(title="Citi Bike 2023 – ML API")

class DurationRequest(BaseModel):
    start_hour: int
    is_weekend: int
    rideable_type: str | None = None

@app.get("/health")
def health():
    return {"status": "ok"}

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

@app.post("/predict/duration")
def predict_duration(req: DurationRequest):
    model_path = "ml/models/duration.pkl"
    meta_path = "ml/feature_meta/duration.json"
    if not os.path.exists(model_path):
        return {"error": "Modelo de duração não encontrado. Treine primeiro."}
    model = joblib.load(model_path)
    meta = json.load(open(meta_path))

    X = pd.DataFrame([{
        "start_hour": req.start_hour,
        "is_weekend": req.is_weekend,
        **{f"rideable_type_{v}": 1 if req.rideable_type==v else 0 for v in meta.get("rideable_types", [])}
    }])
    pred = float(model.predict(X)[0])
    return {"predicted_duration_seconds": pred}

# ------- Spatial endpoints -------
@app.get("/predict/station_demand")
def predict_station_demand(hour: int = 8, dow: int = 2, month: int = 6, is_weekend: int = 0, is_holiday_us: int = 0, top_n: int = 50):
    from sqlalchemy import create_engine
    import pandas as pd, joblib, json, os
    engine = create_engine("sqlite:///data/citibike.db")

    with engine.connect() as con:
        # >>> inclui 'name'
        stations = pd.read_sql("SELECT station_id, lat, lng, name FROM stations", con)
        stats = pd.read_sql("SELECT station_id, station_mean FROM station_stats", con)

    if stations.empty:
        return {"error":"Stations table empty. Run pipelines/build_spatial_marts.py"}

    df = stations.merge(stats, on="station_id", how="left").fillna({"station_mean":0.0})
    df["station_idx"], _ = pd.factorize(df["station_id"], sort=True)
    df["hour"] = hour; df["dow"] = dow; df["month"] = month
    df["is_weekend"] = is_weekend; df["is_holiday_us"] = is_holiday_us

    if not os.path.exists("ml/models/spatial.pkl"):
        return {"error":"Train spatial model first (python ml/train_spatial.py)"}

    m = joblib.load("ml/models/spatial.pkl")
    X = df[["station_idx","hour","dow","month","is_weekend","is_holiday_us","station_mean"]]
    df["pred_count"] = m.predict(X)

    out = df.sort_values("pred_count", ascending=False).head(top_n)
    # >>> devolve também 'name'
    return out[["station_id","name","lat","lng","pred_count","station_mean"]].to_dict(orient="records")


@app.get("/predict/spatial_map")
def predict_spatial_map(hour: int = 8, dow: int = 2, month: int = 6, is_weekend: int = 0, is_holiday_us: int = 0):
    from sqlalchemy import create_engine
    import pandas as pd, joblib, json, os
    engine = create_engine("sqlite:///data/citibike.db")

    with engine.connect() as con:
        # >>> inclui 'name'
        stations = pd.read_sql("SELECT station_id, lat, lng, name FROM stations", con)
        stats = pd.read_sql("SELECT station_id, station_mean FROM station_stats", con)

    if stations.empty:
        return {"type":"FeatureCollection","features":[]}

    df = stations.merge(stats, on="station_id", how="left").fillna({"station_mean":0.0})
    df["station_idx"], _ = pd.factorize(df["station_id"], sort=True)
    df["hour"] = hour; df["dow"] = dow; df["month"] = month
    df["is_weekend"] = is_weekend; df["is_holiday_us"] = is_holiday_us

    if not os.path.exists("ml/models/spatial.pkl"):
        df["pred_count"] = df["station_mean"].fillna(0.0)
    else:
        m = joblib.load("ml/models/spatial.pkl")
        X = df[["station_idx","hour","dow","month","is_weekend","is_holiday_us","station_mean"]]
        df["pred_count"] = m.predict(X)

    feats = []
    for _, r in df.iterrows():
        if pd.isna(r["lat"]) or pd.isna(r["lng"]):
            continue
        feats.append({
            "type":"Feature",
            "properties":{
                "station_id": r["station_id"],
                "name": (r["name"] or ""),          # <<< nome/“endereço”
                "pred_count": float(r["pred_count"]),
                "station_mean": float(r.get("station_mean") or 0.0)
            },
            "geometry":{
                "type":"Point",
                "coordinates":[float(r["lng"]), float(r["lat"])]
            }
        })
    return {"type":"FeatureCollection","features":feats}

