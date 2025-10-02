import os, json, pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from math import sqrt
import numpy as np
from catboost import CatBoostRegressor, Pool
import joblib

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(PROJECT_ROOT, "data", "citibike.db")
engine = create_engine(f"sqlite:///{DB_PATH}")

with engine.connect() as con:
    df = pd.read_sql("""
        SELECT d.station_id, d.hour, d.dow, d.month, d.is_weekend, d.is_holiday_us,
               d.trip_count, s.station_mean
        FROM station_hour_demand d
        LEFT JOIN station_stats s ON s.station_id = d.station_id
    """, con)

if df.empty:
    raise SystemExit("Sem dados. Rode pipelines/build_spatial_marts.py.")

# CatBoost aceita categóricas diretamente
feature_cols = ["station_id","hour","dow","month","is_weekend","is_holiday_us","station_mean"]
target_col   = "trip_count"

X = df[feature_cols].copy()
y = df[target_col].astype(float)

# indices das categóricas (somente 'station_id' aqui)
cat_idx = [0]

# split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

train_pool = Pool(X_train, y_train, cat_features=cat_idx)
val_pool   = Pool(X_val,   y_val,   cat_features=cat_idx)

model = CatBoostRegressor(
    depth=8,
    learning_rate=0.08,
    loss_function="RMSE",
    l2_leaf_reg=3.0,
    iterations=1500,
    random_seed=42,
    od_type="Iter",          # early stopping
    od_wait=50,
    verbose=False
)
model.fit(train_pool, eval_set=val_pool, use_best_model=True)

pred = model.predict(val_pool)
rmse = np.sqrt(mean_squared_error(y_val, pred))
print(f"[CatBoost] Spatial demand RMSE={rmse:.2f} trips")

os.makedirs(os.path.join(PROJECT_ROOT, "ml","models"), exist_ok=True)
os.makedirs(os.path.join(PROJECT_ROOT, "ml","feature_meta"), exist_ok=True)

# salva em dois formatos (cbm nativo e pickle)
model.save_model(os.path.join(PROJECT_ROOT, "ml","models","spatial_catboost.cbm"))
joblib.dump(model, os.path.join(PROJECT_ROOT, "ml","models","spatial_catboost.pkl"))
meta = {"feature_cols": feature_cols, "categorical_cols": ["station_id"], "model":"catboost"}
json.dump(meta, open(os.path.join(PROJECT_ROOT, "ml","feature_meta","spatial_catboost.json"), "w"), indent=2)

print("OK: ml/models/spatial_catboost.(cbm|pkl)")
