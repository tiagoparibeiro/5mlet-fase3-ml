#OK
import os, json, joblib, pandas as pd, numpy as np
from sqlalchemy import create_engine
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

engine = create_engine("sqlite:///data/citibike.db")

# Seleciona apenas o que precisamos para o modelo e para o endpoint atual
with engine.connect() as con:
    df = pd.read_sql(
        """
        SELECT
            duration_sec,
            rideable_type,
            member_casual,
            hour,
            is_weekend
        FROM trips
        WHERE duration_sec > 60 AND duration_sec < 14400
        """,
        con
    )

if df.empty:
    raise SystemExit("Sem dados. Rode pipelines/load_to_sqlite.py.")

# Garantir tipos numéricos em hora/fim de semana
df["hour"] = pd.to_numeric(df["hour"], errors="coerce")
df["is_weekend"] = pd.to_numeric(df["is_weekend"], errors="coerce").fillna(0).astype(int)

# One-hot para categorias usadas pelo endpoint
dummies = []
for col in ["rideable_type", "member_casual"]:
    dummies.append(pd.get_dummies(df[col].astype("category"), prefix=col, drop_first=False))

df = pd.concat([df.drop(columns=["rideable_type", "member_casual"]), *dummies], axis=1)

# Remove linhas sem alvo/feature válidos
df = df.dropna(subset=["duration_sec", "hour"])

X = df.drop(columns=["duration_sec"])
y = df["duration_sec"]

# Split e treino
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

m = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
m.fit(X_train, y_train)
pred = m.predict(X_test)

mae = mean_absolute_error(y_test, pred)
r2 = r2_score(y_test, pred)
print(f"MAE={mae:.1f}s  R2={r2:.3f}")

# Salva modelo e metadados para o endpoint
os.makedirs("ml/models", exist_ok=True)
os.makedirs("ml/feature_meta", exist_ok=True)
joblib.dump(m, "ml/models/duration.pkl")

rideable_types = [c.replace("rideable_type_", "") for c in X.columns if c.startswith("rideable_type_")]
meta = {"rideable_types": rideable_types, "feature_cols": X.columns.tolist()}
with open("ml/feature_meta/duration.json", "w") as f:
    json.dump(meta, f, indent=2)

print("Modelo de duração salvo em ml/models/duration.pkl")
