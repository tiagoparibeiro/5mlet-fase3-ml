import os, json, joblib, pandas as pd
from sqlalchemy import create_engine
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from math import sqrt

engine = create_engine("sqlite:///data/citibike.db")
with engine.connect() as con:
    df = pd.read_sql(
        """
        SELECT d.station_id, d.hour, d.dow, d.month, d.is_weekend, d.is_holiday_us,
               d.trip_count, s.station_mean
        FROM station_hour_demand d
        LEFT JOIN station_stats s ON s.station_id = d.station_id
        """, con
    )

if df.empty:
    raise SystemExit("Sem dados em station_hour_demand. Rode pipelines/build_spatial_marts.py.")

df["station_idx"], _ = pd.factorize(df["station_id"], sort=True)

X = df[["station_idx","hour","dow","month","is_weekend","is_holiday_us","station_mean"]]
y = df["trip_count"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

m = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
m.fit(X_train, y_train)
pred = m.predict(X_test)
rmse = sqrt(mean_squared_error(y_test, pred))
print(f"Spatial demand RMSE={rmse:.2f} trips")

os.makedirs("ml/models", exist_ok=True)
os.makedirs("ml/feature_meta", exist_ok=True)
joblib.dump(m, "ml/models/spatial.pkl")
json.dump({"station_factorized": True}, open("ml/feature_meta/spatial.json","w"))
print("Modelo salvo em ml/models/spatial.pkl")
