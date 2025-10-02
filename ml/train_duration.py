# ml/train_duration.py
import os, json, joblib, numpy as np, pandas as pd
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from math import sqrt

# ===============================
# 1. Conexão com banco SQLite
# ===============================
engine = create_engine("sqlite:///data/citibike.db")
with engine.connect() as con:
    df = pd.read_sql("""
        SELECT 
            duration_sec,
            start_lat, start_lng,
            end_lat, end_lng,
            hour, dow, is_weekend,
            rideable_type, member_casual
        FROM trips
        WHERE duration_sec BETWEEN 60 AND 7200
    """, con)

if df.empty:
    raise SystemExit("Sem dados de viagens. Rode o pipeline antes.")

# ===============================
# 2. Feature Engineering
# ===============================
# Distância Haversine (km)
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1,lon1,lat2,lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371.0 * c

df["distance_km"] = haversine_km(
    df["start_lat"], df["start_lng"],
    df["end_lat"], df["end_lng"]
).fillna(0)

# One-hot encoding para variáveis categóricas
df = pd.get_dummies(df, columns=["rideable_type", "member_casual"], drop_first=False)

# ===============================
# 3. Definição de X e y
# ===============================
feature_cols = [
    "hour", "dow", "is_weekend",
    "distance_km"
] + [c for c in df.columns if c.startswith("rideable_type_") or c.startswith("member_casual_")]

X = df[feature_cols]
y = df["duration_sec"]

# ===============================
# 4. Split treino/teste
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

# ===============================
# 5. Treinamento - Random Forest
# ===============================
rf = RandomForestRegressor(
    n_estimators=400,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

rf_rmse = sqrt(mean_squared_error(y_test, rf_pred))
rf_mae = mean_absolute_error(y_test, rf_pred)
print(f"[RF] RMSE={rf_rmse:.2f} | MAE={rf_mae:.2f} | n_test={len(y_test)}")

os.makedirs("ml/models", exist_ok=True)
os.makedirs("ml/feature_meta", exist_ok=True)
joblib.dump(rf, "ml/models/duration_rf.pkl")
json.dump({"feature_cols": feature_cols}, open("ml/feature_meta/duration_rf.json","w"))
print("Modelo RF salvo.")

# ===============================
# 6. Treinamento - XGBoost
# ===============================
try:
    from xgboost import XGBRegressor
    xgb = XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)

    xgb_rmse = sqrt(mean_squared_error(y_test, xgb_pred))
    xgb_mae = mean_absolute_error(y_test, xgb_pred)
    print(f"[XGB] RMSE={xgb_rmse:.2f} | MAE={xgb_mae:.2f} | n_test={len(y_test)}")

    joblib.dump(xgb, "ml/models/duration_xgb.pkl")
    json.dump({"feature_cols": feature_cols}, open("ml/feature_meta/duration_xgb.json","w"))
    print("Modelo XGB salvo.")
except ImportError:
    print("XGBoost não instalado — pulei modelo XGB.")
