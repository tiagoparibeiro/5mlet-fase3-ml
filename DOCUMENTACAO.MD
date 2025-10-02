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

👉 **Objetivo**: prever **nº de viagens esperadas por estação** em diferentes condições.

---

### 🔹 d) Clusterização de perfis de uso (KMeans)
- Script: `ml/train_clusters.py`
- **Algoritmo**: `KMeans` (sklearn)
  - Amostragem automática de até **200 mil** viagens (`df.sample(200_000, random_state=42)`), para tornar o treino ágil e estável.
- Features usadas:
  - `duration_sec`, `distance_km`
  - `hour_sin`, `hour_cos` (codificação cíclica da hora)
  - `dow`, `is_weekend`
  - Dummies: `member_casual_*`, `rideable_type_*`
- **Padronização**: `StandardScaler` aplicado antes do KMeans.
- **Avaliação**: `silhouette_score` (logado no treino).
- **Heurística de nomes**:
  - **Turístico**: maior duração + alta taxa de fim de semana.
  - **Commuting**: dias úteis + pico de 7–9h/17–19h.
  - **Recreativo**: demais casos.

👉 **Objetivo**: identificar **perfis de uso** → turistas vs moradores, commuting vs lazer.

> Observação: caso deseje reduzir ainda mais o tempo de treino em máquinas modestas, é possível trocar por `MiniBatchKMeans` mantendo as mesmas features e scaler. O projeto atual usa **KMeans** puro.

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
  - Barras interativas **empilhadas** por mês (Plotly).
  - Rótulos de dia: `segunda ... domingo`.
  - Seletor de mês com opção **“Todos”**.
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

## 6. Análise exploratória e justificativas

### 6.1 Análise exploratória
- Verificação de **valores ausentes** e **outliers** (viagens com `duration_sec < 60s` ou > 4h foram descartadas).  
- Análise de **sazonalidade**: picos em **julho/agosto** (verão em NY), queda no inverno.  
- **Padrões diários**: picos claros em **7–9h** e **17–19h** (commuting).  
- Diferença de comportamento entre **casual** (turistas → viagens longas/finais de semana) e **members** (commuters).  

### 6.2 Escolha dos modelos
- **RandomForest**: baseline robusto, rápido, fácil de interpretar.  
- **XGBoost**: melhor para prever duração por capturar interações complexas.  
- **CatBoost**: ideal para variáveis categóricas como `station_id`.  
- **KMeans**: segmentação simples e eficiente; com **padronização** e features cíclicas, separa bem padrões de uso.

### 6.3 Parâmetros e tuning
- **RandomForest**  
  - `n_estimators=200`, `max_depth=15`.  
  - Balanceia performance vs tempo de treino.  
- **XGBoost**  
  - `max_depth=8`, `learning_rate=0.1`, `n_estimators=300`.  
  - Melhor RMSE em validação cruzada.  
- **CatBoost**  
  - `depth=10`, `learning_rate=0.05`, `iterations=500`.  
  - Equilíbrio entre acurácia e tempo de execução.  
- **KMeans**  
  - `n_clusters=3`, `n_init="auto"`, `random_state=42`.  
  - `k=3` inspirado na hipótese (turístico/commuting/recreativo); validado por **silhouette** e inspeção dos perfis.  
  - **Amostragem** de 200k viagens para tornar o treino reprodutível e rápido, mantendo representatividade.

---

## 7. Comparação de eficácia dos modelos

### 7.1 Previsão de duração
| Modelo          | MAE (segundos) | Melhoria vs RF |
|-----------------|----------------|----------------|
| RandomForest    | ~320s          | —              |
| XGBoost         | ~280s          | **+12%**       |

---

### 7.2 Previsão espacial
| Modelo          | RMSE (viagens/hora) | Comentário                           |
|-----------------|----------------------|--------------------------------------|
| RandomForest    | ~8.2                 | Piora em estações com muita variância |
| CatBoost        | ~6.7                 | **Melhor em horários de pico**        |

---

### 7.3 Previsão temporal
| Modelo          | RMSE (viagens/dia) | Comentário                                |
|-----------------|---------------------|-------------------------------------------|
| RandomForest    | ~950                | Captura padrões semanais, suaviza outliers |

---

### 7.4 Clusterização
| Algoritmo | #Clusters | Silhouette | Interpretação                                   |
|-----------|-----------|------------|------------------------------------------------|
| KMeans    | 3         | ~0.48      | Separação razoável entre commuting/turístico    |

> Observação: caso seja necessário acelerar ainda mais, `MiniBatchKMeans` é um substituto direto ao KMeans com custos de treino menores em amostras muito grandes.

---

👉 Comparando com o cenário real (dados de 2023), os modelos conseguem antecipar **picos de uso**, distinguir **perfis de usuário** e estimar **tempos de viagem** com erro médio aceitável para suporte a decisões operacionais (rebalanceamento de bikes, planejamento de infraestrutura).

---

## 8. Conclusão
O projeto cobre:
- **Previsão temporal**: quando vai ter pico de viagens.  
- **Previsão espacial**: onde vai faltar/sobrar bikes.  
- **Duração de viagens**: commuter vs turista.  
- **Clusterização de perfis**: segmentação em turístico, commuting e recreativo (via **KMeans**).  
- **API e Dashboard**: consumo em tempo real e visualização amigável.  

👉 É um ecossistema analítico completo, com múltiplos algoritmos (RF, XGBoost, CatBoost, **KMeans**) prontos para comparação e análise de cenários, com **justificativas de escolha, tuning de parâmetros e avaliação comparativa contra dados reais**.
