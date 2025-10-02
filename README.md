# Citi Bike 2023 – End‑to‑End ML Project (com modelo espacial + mapa)

Pipeline completo usando o dataset **NYC Citi Bike Ride Share System Data 2023** (Kaggle):
- **Ingestão automática** (Kaggle API) → `data/raw/`
- **SQLite** (`data/citibike.db`) com **enriquecimento**: feriado EUA, mês, ano, dia da semana, fim de semana, hora, estação do ano
- **Modelos ML**:
  - Temporal: previsão de **nº de viagens** por hora/dia
  - Duração: regressão do tempo de viagem
  - **Espacial**: previsão de **demanda por estação/hora** + mapa (pydeck)
- **API (FastAPI)** de previsões
- **Dashboard (Streamlit)** com série temporal e **mapa de demanda**

## INFORMAÇÕES TÉCNICAS
Para informações mais detalhadas, use a [Documentação](/DOCUMENTACAO.MD)

## Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Configurar **Kaggle API**: gere `kaggle.json` em https://www.kaggle.com → Profile → Account → Create New Token  
Coloque em `~/.kaggle/kaggle.json` (Linux/Mac) ou `C:\Users\SEU_USUARIO\.kaggle\kaggle.json` (Windows) e dê permissão 600 (Linux/Mac).

## Pipeline
```bash
# 1) Baixar dataset
python pipelines/ingest_kaggle.py

# 2) Carregar no SQLite + enriquecer
python pipelines/load_to_sqlite.py --chunksize 200000

# 3) Construir marts espaciais (estações, demanda por hora)
python pipelines/build_spatial_marts.py

# 4) Treinar modelos
python ml/train_timeseries.py --freq H
python ml/train_timeseries.py --freq D
python ml/train_duration.py
python ml/train_spatial.py
python ml/train_clusters.py
python ml/train_duration_xgb.py
python ml/train_spatial_catboost.py

# 5) Valide os modelos
python ml/validate_models.py

# 6) Gere os gráficos
python ml/plots/separability_clusters.py
python ml/plots/feature_distributions.py
python ml/plots/feature_importance_and_correlation.py
python ml/plots/spatial_roc.py

# 7) API
uvicorn app.main:app --reload

# 8) Dashboard
streamlit run dashboard/app.py
```

## Endpoints úteis
- `GET /predict/trips?freq=H&horizon=24` – previsão pontual (one-step) da demanda agregada
- `POST /predict/duration` – previsão de duração (segundos)
- `GET /predict/station_demand?...` – ranking de estações previstas para um horário
- `GET /predict/spatial_map?...` – GeoJSON-like para o mapa