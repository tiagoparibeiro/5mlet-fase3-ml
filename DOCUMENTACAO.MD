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

### 🔹 a) Previsão temporal (viagens por hora/dia)
- Script: `ml/train_timeseries.py`
- Algoritmo: **RandomForestRegressor**
- Features:
  - `lag_1`, `lag_2`, `lag_24`
  - `ma_3`, `ma_7`
- Objetivo: prever **nº de viagens futuras**.
- Frequências:
  - `H` → visão horária (picos matinais/vespertinos).
  - `D` → visão diária (sazonalidade semanal/anual).

---

### 🔹 b) Previsão da duração da viagem
- Script: `ml/train_duration.py`
- Algoritmo: **RandomForestRegressor**
- Features:
  - `hour`, `is_weekend`
  - One-hot de `rideable_type` e `member_casual`
- Objetivo: prever **tempo de viagem esperado** (1–240 min).
- Motivação:
  - Mistura de variáveis categóricas e numéricas.
  - Boa interpretabilidade das features.

---

### 🔹 c) Previsão espacial (demanda por estação)
- Script: `ml/train_spatial.py`
- Algoritmo: **RandomForestRegressor**
- Features:
  - `station_idx` (fatorizado)
  - `hour`, `dow`, `month`, `is_weekend`, `is_holiday_us`
  - `station_mean` (baseline histórico)
- Objetivo: prever **nº de viagens em cada estação** sob condições específicas.
- Motivação:
  - Captura diferenças entre estações sem precisar de um modelo por estação.
  - Usa histórico como baseline (Mean) e ajusta via features.

---

## 3. API (FastAPI)
Endpoints principais (`app/main.py`):
- `GET /predict/trips?freq=H|D` → previsão de viagens (hora/dia).  
- `POST /predict/duration` → previsão de duração da viagem.  
- `GET /predict/station_demand` → ranking de estações com maior demanda prevista.  
- `GET /predict/spatial_map` → GeoJSON para visualização no mapa.  

Modelos e metadados são carregados de `ml/models/` e `ml/feature_meta/`.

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

---

## 5. Interpretação dos resultados

### Pred
- Saída do modelo de ML.
- **Previsão do nº de viagens esperadas** para a estação/hora/mês/condições escolhidas.

### Mean
- Média histórica de viagens por estação (baseline).
- Representa o “normal” de cada estação.

👉 Comparar `Previsão (pred)` vs `Média Histórica (mean)` ajuda a identificar:
- Estações que terão **mais demanda do que o normal** (precisam de bikes extras).
- Estações com **menos demanda do que o normal** (podem ceder bikes).

---

## 6. Motivação das escolhas técnicas
- **RandomForestRegressor** em todos os modelos:
  - Robusto a outliers.
  - Funciona bem com variáveis categóricas (via one-hot ou fatorização).
  - Bom equilíbrio entre performance e interpretabilidade.
- **SQLite**:
  - Banco leve, portátil e rápido para análise local.
- **FastAPI**:
  - Exposição dos modelos como serviços REST.
  - Integra facilmente com dashboards e outras aplicações.
- **Streamlit + Plotly + Pydeck**:
  - Interface intuitiva e interativa.
  - Permite explorar insights visuais de tempo, espaço e comportamento.

---

## 7. Resumo final
O projeto integra **pipeline de ingestão e enriquecimento**, **marts de dados**, **modelos preditivos** e um **dashboard interativo**:

- **Temporal**: quando acontecem os picos de demanda.  
- **Espacial**: onde as bikes vão faltar ou sobrar.  
- **Duração**: quanto tempo duram as viagens (commuting vs recreativo).  

É uma prova de conceito de um sistema analítico completo, útil para **operadores de bike sharing** planejarem redistribuição, capacidade e sustentabilidade.
