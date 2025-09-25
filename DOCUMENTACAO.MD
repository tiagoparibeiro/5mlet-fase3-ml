# 🚲 Projeto Citi Bike 2023 – Documentação

## 1. Pipeline de Dados

### 1.1 Ingestão
- Dataset do Kaggle: **NYC Citi Bike Ride Share System Data 2023**.  
- Baixado via **Kaggle API** (`pipelines/ingest_kaggle.py`).  
- Arquivos `.csv` extraídos para `data/raw/`.

### 1.2 Carregamento e Enriquecimento
- CSVs carregados em **SQLite** (`data/citibike.db`).  
- Script: `pipelines/load_to_sqlite.py`.  
- Enriquecimentos adicionados:
  - `duration_sec` → duração da viagem.  
  - `year`, `month`, `day`, `hour`, `dow`.  
  - `is_weekend` e `is_holiday_us`.  
  - `season` (inverno, primavera, verão, outono).

### 1.3 Marts espaciais
Script: `pipelines/build_spatial_marts.py`.
- **stations**: ID, nome, lat/lng.  
- **station_hour_demand**: nº de viagens por estação/hora.  
- **station_stats**: média histórica de viagens por estação (`station_mean`).  

---

## 2. Modelos de Machine Learning

### 🔹 a) Previsão temporal (RandomForestRegressor)
- Script: `ml/train_timeseries.py`
- Previsão de **nº de viagens** por hora/dia.
- Features: lags (`lag_1`, `lag_24`), médias móveis (`ma_3`, `ma_7`), dow, mês.
- **Uso**: planejamento de capacidade (picos de rush matinal/vespertino, fins de semana vs dias úteis).

---

### 🔹 b) Previsão da duração da viagem (RandomForest + XGBoost)
- **RandomForestRegressor**
  - Baseline já implementado em `ml/train_duration.py`.
  - Boa performance em variáveis tabulares mistas.

- **XGBoost**
  - Script: `ml/train_duration_xgb.py`
  - Algoritmo de **gradient boosting** com árvores.
  - Geralmente supera RandomForest em RMSE/MAE.
  - Features usadas:
    - Hora de início (`hour`)
    - Fim de semana (`is_weekend`)
    - Tipo de bike (`rideable_type`)
    - Tipo de usuário (`member_casual`)
  - **Vantagens**:
    - Captura interações não lineares.
    - Melhor performance em datasets grandes.
    - Regularização contra overfitting.

👉 **Objetivo**: prever **tempo de viagem esperado** (commute curto vs turístico longo).

---

### 🔹 c) Previsão espacial (RandomForest + CatBoost)
- **RandomForestRegressor**
  - Baseline em `ml/train_spatial.py`.
  - Precisa fatorizar `station_id`.

- **CatBoostRegressor**
  - Script: `ml/train_spatial_catboost.py`
  - CatBoost trata **categóricas nativamente** (`station_id` como string).
  - Features:
    - Estação (`station_id`)
    - Hora, dow, mês, fim de semana, feriado
    - Média histórica (`station_mean`)
  - **Vantagens**:
    - Simplicidade (sem one-hot gigante).
    - Melhor interpretação para variáveis categóricas de alta cardinalidade.
    - Bom RMSE em demanda espacial.

👉 **Objetivo**: prever **nº de viagens esperadas por estação** em diferentes condições.

---

### 🔹 d) Clusterização de perfis de uso (MiniBatchKMeans)
- Script: `ml/train_clusters.py`
- **Algoritmo padrão**: `MiniBatchKMeans`
  - Amostragem automática (200k registros).
  - Muito mais rápido que KMeans clássico em milhões de linhas.
- Features usadas:
  - `duration_sec`, `distance_km`
  - `hour_sin`, `hour_cos` (cíclico)
  - `dow`, `is_weekend`
  - Tipo de usuário (`member_casual`)
  - Tipo de bike (`rideable_type`)
- **Heurística de nomeação dos clusters**:
  - **Turístico**: viagens longas, finais de semana, horários variados.
  - **Commuting**: dias úteis, horários de pico (7–9h, 17–19h).
  - **Recreativo**: viagens curtas/moderadas, horários dispersos.

👉 **Objetivo**: identificar **perfis de uso** → turistas vs moradores, commuting vs lazer.

---

## 3. API (FastAPI)
- Endpoints permitem escolher modelo:
  - `/predict/duration?model=rf|xgb`
  - `/predict/spatial_map?model=rf|catboost`
- Clusters:
  - `POST /cluster/predict` → retorna cluster (`turístico`, `commuting`, `recreativo`).
  - `GET /cluster/summary` → resumo estatístico por cluster.

---

## 4. Dashboard (Streamlit)
Script: `dashboard/app.py`.

### Funcionalidades
- **Visão temporal**
  - Série temporal interativa (Plotly).
  - Filtro `Visão diária` ou `Visão por hora`.
- **Média por dia da semana**
  - Barras interativas (Plotly).
  - Rótulos de dia: `segunda ... domingo`.
  - Filtro por mês (`janeiro ... dezembro` ou todos).
- **Mapa interativo (Pydeck)**
  - Exibe bolhas proporcionais à demanda prevista por estação.
  - Tooltip mostra:
    - `StationId`
    - `Nome` (endereço da estação)
    - `Previsão` (previsão do modelo)
    - `Média Histórica` (média histórica)
- **Clusters**:
  - Gráfico de pizza: participação por cluster.
  - Tabela: métricas médias (duração, distância, % fim de semana, hora).
  - Scatter: duração × distância (cores = clusters).

---

## 5. Interpretação dos resultados

### Pred
- Previsão do modelo treinado (XGBoost, CatBoost ou RF).

### Mean
- Baseline histórico (média por estação ou período).

### Cluster Labels
- **Turístico**: viagem longa, fim de semana, uso casual.
- **Commuting**: viagens curtas/médias, dias úteis, horários de pico.
- **Recreativo**: viagens médias, horários dispersos.

---

## 6. Por que essas escolhas?

- **RandomForest**: 
  - Baseline robusto, rápido de treinar, fácil de interpretar.
- **XGBoost**: 
  - Melhora performance em regressão tabular (duração).
- **CatBoost**: 
  - Excelente em categóricas de alta cardinalidade (`station_id`).
- **MiniBatchKMeans**: 
  - Rápido e escalável para milhões de viagens.
- **SQLite**:
  - Banco leve, portátil e rápido para análise local.
- **FastAPI**:
  - Exposição dos modelos como serviços REST.
  - Integra facilmente com dashboards e outras aplicações.
- **Streamlit + Plotly + Pydeck**:
  - Interface intuitiva e interativa.
  - Permite explorar insights visuais de tempo, espaço e comportamento.

---

## 7. Conclusão
O projeto agora cobre:
- **Previsão temporal**: quando vai ter pico de viagens.
- **Previsão espacial**: onde vai faltar/sobrar bikes.
- **Duração de viagens**: commuter vs turista.
- **Clusterização de perfis**: segmentação em turístico, commuting e recreativo.
- **API e Dashboard**: consumo em tempo real e visualização amigável.

👉 É um ecossistema analítico completo, com múltiplos algoritmos (RF, XGBoost, CatBoost, KMeans) prontos para comparação e análise de cenários.