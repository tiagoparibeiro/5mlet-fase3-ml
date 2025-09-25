import os, json, joblib, pandas as pd, numpy as np
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

# caminho absoluto do DB
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DB_PATH = os.path.join(PROJECT_ROOT, "data", "citibike.db")
engine = create_engine(f"sqlite:///{DB_PATH}")

with engine.connect() as con:
    df = pd.read_sql("""
        SELECT duration_sec, rideable_type, member_casual, hour, is_weekend
        FROM trips
        WHERE duration_sec BETWEEN 60 AND 14400
    """, con)

if df.empty:
    raise SystemExit("Sem dados. Rode pipelines/load_to_sqlite.py.")

# sanity types
df["hour"] = pd.to_numeric(df["hour"], errors="coerce")
df["is_weekend"] = pd.to_numeric(df["is_weekend"], errors="coerce").fillna(0).astype(int)

# one-hot categorias
for col in ["rideable_type","member_casual"]:
    df = pd.concat([df.drop(columns=[col]),
                    pd.get_dummies(df[col].astype("category"),
                                   prefix=col, drop_first=False)], axis=1)

df = df.dropna(subset=["duration_sec","hour"])
X = df.drop(columns=["duration_sec"])
y = df["duration_sec"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# XGBoost Regressor (CPU). Se tiver GPU: tree_method="hist", device="cuda"
model = XGBRegressor(
    n_estimators=800,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="reg:squarederror",
    tree_method="hist",
    random_state=42,
)
model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

pred = model.predict(X_val)
mae = mean_absolute_error(y_val, pred)
r2  = r2_score(y_val, pred)
print(f"[XGB] MAE={mae:.1f}s  R2={r2:.3f}")

os.makedirs(os.path.join(PROJECT_ROOT, "ml","models"), exist_ok=True)
os.makedirs(os.path.join(PROJECT_ROOT, "ml","feature_meta"), exist_ok=True)

joblib.dump(model, os.path.join(PROJECT_ROOT, "ml","models","duration_xgb.pkl"))

rideable_types = [c.replace("rideable_type_","") for c in X.columns if c.startswith("rideable_type_")]
meta = {"rideable_types": rideable_types, "feature_cols": X.columns.tolist(), "model":"xgboost"}
json.dump(meta, open(os.path.join(PROJECT_ROOT, "ml","feature_meta","duration_xgb.json"), "w"), indent=2)

print("OK: ml/models/duration_xgb.pkl")
