import os, argparse, json, joblib, pandas as pd
from sqlalchemy import create_engine
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
from math import sqrt

parser = argparse.ArgumentParser()
parser.add_argument("--freq", choices=["H","D"], default="H")
args = parser.parse_args()

engine = create_engine("sqlite:///data/citibike.db")
with engine.connect() as con:
    df = pd.read_sql("SELECT started_at as ts FROM trips", con, parse_dates=["ts"])

if df.empty:
    raise SystemExit("Sem dados. Rode pipelines/load_to_sqlite.py.")

series = df.set_index("ts").sort_index().resample(args.freq).size().to_frame("y")
feat = series.copy()
feat["lag_1"] = feat["y"].shift(1)
feat["lag_2"] = feat["y"].shift(2)
feat["lag_24"] = feat["y"].shift(24 if args.freq=="H" else 1)
feat["ma_3"] = feat["y"].rolling(3).mean()
feat["ma_7"] = feat["y"].rolling(7 if args.freq=="D" else 24).mean()
feat.dropna(inplace=True)

X = feat.drop(columns=["y"]); y = feat["y"]

tscv = TimeSeriesSplit(n_splits=5)
best_rmse, best_model = 1e18, None
for i,(tr,te) in enumerate(tscv.split(X)):
    m = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
    m.fit(X.iloc[tr], y.iloc[tr])
    pred = m.predict(X.iloc[te])
    rmse = sqrt(mean_squared_error(y.iloc[te], pred))
    print(f"Fold {i+1} RMSE={rmse:.2f}")
    if rmse < best_rmse: best_rmse, best_model = rmse, m

os.makedirs("ml/models", exist_ok=True); os.makedirs("ml/feature_meta", exist_ok=True)
joblib.dump(best_model, f"ml/models/trips_{args.freq}.pkl")
json.dump({"feature_cols": X.columns.tolist()}, open(f"ml/feature_meta/trips_{args.freq}.json","w"))
print(f"Salvo ml/models/trips_{args.freq}.pkl (best RMSE={best_rmse:.2f})")
