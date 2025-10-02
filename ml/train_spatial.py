# ml/train_spatial.py
import os
import json
import joblib
import pandas as pd
from sqlalchemy import create_engine
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from math import sqrt

DB_URL = "sqlite:///data/citibike.db"
engine = create_engine(DB_URL)

# ========== 1. Carregar dados ==========
print("📥 Carregando dados espaciais...")
with engine.connect() as con:
    df = pd.read_sql(
        """
        SELECT d.station_id, d.hour, d.dow, d.month, d.is_weekend, d.is_holiday_us,
               d.trip_count, s.station_mean
        FROM station_hour_demand d
        LEFT JOIN station_stats s ON s.station_id = d.station_id
        """,
        con
    )

if df.empty:
    raise SystemExit("Sem dados em station_hour_demand. Rode pipelines/build_spatial.py.")

print(f"✅ {len(df)} registros carregados.")

# ========== 2. Pré-processamento ==========
# Factorize station_id → índice numérico estável
df["station_idx"], station_uniques = pd.factorize(df["station_id"], sort=True)

feature_cols = ["station_idx", "hour", "dow", "month", "is_weekend", "is_holiday_us", "station_mean"]
target_col = "trip_count"

X = df[feature_cols]
y = df[target_col]

# ========== 3. Split treino/teste ==========
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)
print(f"Split: {len(X_train)} treino / {len(X_test)} teste")

# ========== 4. Treinamento ==========
print("Treinando modelo RandomForest...")
model = RandomForestRegressor(
    n_estimators=400,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# ========== 5. Avaliação ==========
y_pred = model.predict(X_test)
rmse = sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print(f"RMSE: {rmse:.2f} viagens")
print(f"MAE: {mae:.2f} viagens")

# ========== 6. Salvar artefatos ==========
os.makedirs("ml/models", exist_ok=True)
os.makedirs("ml/feature_meta", exist_ok=True)

# Modelo
joblib.dump(model, "ml/models/spatial.pkl")

# Metadados
meta = {
    "feature_cols": feature_cols,
    "target_col": target_col,
    "model_type": "RandomForest",
    "encoding": "factorize",
    "station_uniques": station_uniques.tolist(),
    "rmse": rmse,
    "mae": mae,
    "n_train": len(X_train),
    "n_test": len(X_test)
}
json.dump(meta, open("ml/feature_meta/spatial.json", "w"), indent=2)

print("Modelo salvo em ml/models/spatial.pkl")
print("Metadados salvos em ml/feature_meta/spatial.json")
