# Informe Técnico Final — O.N.E. E.Y.E. M.O.N.S.T.E.R.

**Proyecto:** O.N.E. E.Y.E. M.O.N.S.T.E.R. (*Observational Network Engine for Estimating Yield & Evaluating Mobility Over Nationwide Spatial Traffic & Environmental Resources*)  
**Versión del modelo evaluado:** `m30-2024-v1` (`models/m30-2024-v1/`)  
**Huella del dataset integrado (`dataset_fingerprint`):** `56524b27704fd3b3189ff358718c4aaa3deea50feb867abef5f434bd836bd61b`  
**Fecha de cierre técnico y validación:** 10 de diciembre de 2026 *(calendario base de entrega final: 15 de diciembre de 2026)*  
**Equipo de desarrollo:**
- **Adriel Reyes** — Inteligencia Artificial (Ingeniería de Características, Modelado Predictivo y Auditoría de Rendimiento H6)
- **Bruno Morales** — Ingeniería de Datos (Adquisición, Normalización, Meteorología Híbrida y Calidad H2)
- **F. Gabriel Ruiz** — Arquitectura Software, Interfaz de Consola (TUI) y Empaquetado MVP

---

## 1. Resumen Ejecutivo

### 1.1 Objetivos y alcance del MVP
**O.N.E. E.Y.E. M.O.N.S.T.E.R.** es una aplicación de consola (**TUI**, *Terminal User Interface*) que se ejecuta **100 % en local** para predecir, por sensor de la M-30 de Madrid y franja horaria futura:

1. El **estado previsto del tráfico** (`Fluido`, `Moderado`, `Denso` o `Retención`).
2. La **distribución de probabilidad** asociada a cada una de las cuatro clases.
3. La **demora adicional estimada**, expresada en minutos por kilómetro (**`min/km`**) sobre un tramo de referencia $L = 1.0\text{ km}$ (escalable en pantalla a la distancia indicada por el usuario).
4. Las **condiciones meteorológicas** aplicadas en la inferencia y los **avisos explícitos de calidad** cuando alguna variable no está disponible.

De acuerdo con los principios inmutables de `docs/CONSTITUTION.md` y el alcance de `docs/PLAN.md`, el Producto Mínimo Viable (MVP) excluye servidores web, bases de datos externas, microsimulación vehicular, control semafórico y cálculo de rutas origen-destino.

### 1.2 Síntesis de resultados clave y cumplimiento de hitos

| Hito / Criterio | Métrica / Evidencia medida | Umbral objetivo | Estado | Referencia en el repositorio |
| :--- | :--- | :---: | :---: | :--- |
| **H2 · Calidad e integración de datos** | `2,348,625 / 2,348,898` horas completas (**`99.99 %`**, ratio `0.999884`) sobre `306` sensores | $\ge 95.0\ \%$ | **CUMPLE** | `data/processed/h2_quality_report.json` |
| **H4 · Clasificación (validación)** | `HistGradientBoostingClassifier`: `Macro F1 = 0.7803` (`Retención F1 = 0.7594`) | $> 0.75$ | **CUMPLE** *(en val)* | `models/m30-2024-v1/evaluation.json` |
| **H4 · Clasificación (test único)** | `HistGradientBoostingClassifier`: **`Macro F1 = 0.7062`** (`Retención F1 = 0.6643`, recall `85.58 %`) | $> 0.75$ | **NO CUMPLE** *(en test)* | `models/m30-2024-v1/evaluation.json` |
| **H4 · Regresión (test único)** | `HistGradientBoostingRegressor`: **`MAE = 0.1951 min/km`** (`RMSE = 0.8050`, `MedAE = 0.0793`) | $< 5.0\text{ min/km}$ | **CUMPLE** | `models/m30-2024-v1/evaluation.json` |
| **H6 · Latencia de inferencia real** | Consulta de 24 h cacheadas (30 rep., sensor `3488`): **`p95 = 31.76 ms`** (`p50 = 20.67 ms`) | $< 1000\text{ ms}$ (`< 1 s`) | **CUMPLE** | `data/processed/h6_real_audit.json` |
| **H6 · Consumo de memoria real** | Pico de memoria residente del proceso: **`239.78 MB`** | $< 4000\text{ MB}$ (`< 4 GB`) | **CUMPLE** | `data/processed/h6_real_audit.json` |
| **Calidad de código y pruebas** | Suite `pytest` (`104 passed`) y `ruff check .` (`All checks passed!`) | 0 fallos / 0 errores | **CUMPLE** | `tests/` |

Con total transparencia científica, se reporta que el clasificador supera el umbral objetivo en `validation` (`0.7803`, noviembre de 2024), pero desciende a **`0.7062`** (`no_cumple`) en la evaluación única de `test` (diciembre de 2024). En la Sección 5.3 se documentan las causas estructurales y estacionales de esta desviación sin reajustar hiperparámetros contra `test`.

---

## 2. Arquitectura del Sistema y Principios de Diseño

### 2.1 Principios arquitectónicos
El diseño del sistema responde directamente a `docs/CONSTITUTION.md`:
- **Autosuficiencia local:** ejecución íntegra en consola mediante Python (`textual` y `rich`) sin demonios ni servicios remotos propios.
- **Prioridad *core-first*:** el núcleo de ingesta, *features* y modelado (`H2`–`H4`) se validó antes de acoplar la interfaz visual definitiva (`H5`–`H6`), manteniendo contratos compartidos para trabajo paralelo con `MockPredictionService`.
- **Desacoplamiento estricto:** ninguna lógica analítica, lectura de Parquet, llamada HTTP ni transformación de `pandas` reside en `tui/`.
- **Integridad y cero *data leakage*:** los datos crudos bajo `data/raw/` son inmutables (protegidos por SHA-256 en `data/manifest.csv`) y todo parámetro aprendido (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, $v^{\text{ff}}_s$ y pesos de clase) se ajusta exclusivamente sobre `train`.

### 2.2 Organización modular en `src/one_eye_monster/`

| Capa / Módulo | Componentes principales | Responsabilidad |
| :--- | :--- | :--- |
| **`data/`** | `MadridTrafficLoader`, `MadridSensorCatalogLoader`, `HourlyTrafficAggregator`, `MadridWeatherLoader`, `MadridWeatherStationCatalog`, `NearestWeatherStationResolver`, `FileWeatherCache`, `OpenMeteoClient`, `MadridDatasetBuilder` (`build_dataset.py`) | Ingesta por *chunks*, normalización de esquemas, cuarentena DST, agregación horaria, caché persistente Open-Meteo, cruce geográfico/temporal y exportación Parquet. |
| **`features/`** | `ChronologicalSplitConfig`, `split_chronologically`, `TrafficStateLabeler`, `DelayLabeler`, `CyclicalFeatures`, `MadridCalendarFeatures`, `TrafficFeaturePipeline` | División cronológica global, generación de etiquetas sin fuga, variables trigonométricas, calendario dinámico de festivos de Madrid y *allowlist* `sklearn`. |
| **`models/`** | `contracts.py` (`TrafficState`, `WeatherSummary`, `ForecastRequest`, `ForecastPoint`, `ForecastResult`, `PredictionService`), `errors.py`, `request_validation.py`, `CongestionTrainer`, `DelayTrainer`, `ModelArtifact`, `TrafficPredictor`, `TrafficPredictionService`, `train_pipeline.py` | Contratos DTO, jerarquía `PredictionError`, validación temporal/DST de peticiones, entrenamiento y selección en dos etapas, serialización verificada por SHA-256 e inferencia pura. |
| **`tui/`** | `OneEyeMonsterApp`, `MockPredictionService` | Captura de consultas en terminal, presentación de tablas/alertas y modo demostración desacoplado. |
| **`main.py`** | `create_app`, `main` | Único punto de composición de dependencias y CLI (`--demo`, `--model-dir`, `--sensor-catalog`, `--weather-cache-dir`). |

### 2.3 Aislamiento estricto verificado por AST
El cumplimiento de las fronteras entre capas no se confía a convenciones informales: `tests/models/test_layer_isolation.py` analiza el árbol de sintaxis abstracta (**AST**) de todos los ficheros Python bajo `src/one_eye_monster/` e impone las siguientes invariantes:

- `models/contracts.py` y `models/errors.py` no tienen ningún *import* interno del paquete `one_eye_monster`.
- `models/request_validation.py` únicamente puede importar `contracts` y `errors`.
- `tui/` solo puede importar `contracts`, `errors`, `request_validation` y módulos de `tui/`; tiene prohibidos `pandas`, `numpy`, `sklearn`, `xgboost`, `joblib` y librerías de red (`urllib`, `http`, `requests`, `httpx`).
- `data/` nunca importa de `models/` ni de `tui/`.
- `features/` nunca importa de `models/`, `tui/`, red ni librerías visuales (`rich`, `textual`).
- `models/inference.py` solo importa `contracts`, `errors` y `artifact` (prohibidos red, `pathlib`, `zoneinfo`, `rich`, `textual`, `data/` y `features/`).
- `models/service.py` nunca importa `tui/`, `rich`, `textual` ni `models.training`.

### 2.4 Diagrama de arquitectura y flujo de datos

```mermaid
flowchart LR
    subgraph DATA["Capa data/"]
        RAW["data/raw/<br/>Tráfico M30 + Catálogo + Clima Madrid + Open-Meteo"]
        ING["MadridTrafficLoader + HourlyTrafficAggregator<br/>+ MadridWeatherLoader + OpenMeteoClient"]
        CACHE["FileWeatherCache<br/>(archive sin TTL / forecast TTL 15 min)"]
        PARQ["data/processed/integrated_hourly/<br/>(13 ficheros Parquet)"]
        RAW --> ING --> PARQ
        CACHE <--> ING
    end

    subgraph FEAT["Capa features/"]
        SPLIT["split_chronologically<br/>(T0 < T1 < T2 < T3)"]
        LAB["TrafficStateLabeler + DelayLabeler"]
        PIPE["TrafficFeaturePipeline<br/>(304 features, allowlist)"]
        PARQ --> SPLIT --> LAB --> PIPE
    end

    subgraph MOD["Capa models/"]
        TR["CongestionTrainer + DelayTrainer<br/>(train_pipeline.py en 2 etapas)"]
        ART["ModelArtifact m30-2024-v1<br/>(.joblib + SHA-256 + metadata/evaluation)"]
        INF["TrafficPredictor<br/>(inferencia pura)"]
        SRV["TrafficPredictionService<br/>(PredictionService + PredictionError)"]
        PIPE --> TR --> ART --> INF --> SRV
        CACHE --> SRV
    end

    subgraph TUI["Capa tui/ y main.py"]
        MAIN["main.py (create_app)"]
        APP["OneEyeMonsterApp<br/>(Textual / Rich)"]
        MOCK["MockPredictionService (--demo)"]
        MAIN --> APP
        SRV --> APP
        MOCK -. "mismo contrato" .-> APP
    end
```

### 2.5 Contratos DTO y política de errores
Toda comunicación entre la TUI y la lógica de negocio atraviesa el protocolo `PredictionService` mediante `dataclasses` inmutables (`frozen=True`) definidas en `src/one_eye_monster/models/contracts.py`:
- **`TrafficState(IntEnum)`:** `FLUIDO = 0`, `MODERADO = 1`, `DENSO = 2`, `RETENCION = 3`.
- **`ForecastRequest`:** `(sensor_id: int, start_at: datetime, end_at: datetime)` en intervalo semiabierto `[start_at, end_at)` con zona horaria obligatoria.
- **`ForecastPoint`:** `(timestamp, traffic_state, state_probabilities, delay_minutes_per_km, weather_summary, warnings)`.
- **`ForecastResult`:** `(sensor_id, sensor_name, points, generated_at, model_version)`.

La política de errores (`src/one_eye_monster/models/errors.py`) prohíbe los fallos silenciosos y se articula bajo la excepción base **`PredictionError`**:
- `InvalidForecastRequestError`: fechas sin zona horaria, no alineadas a hora en punto, en el pasado, rango invertido/vacío o instante local inexistente (salto DST de primavera).
- `UnknownSensorError`: `sensor_id` ausente del catálogo M-30 o fuera de `supported_sensor_ids` del artefacto cargado.
- `WeatherUnavailableError`: ausencia de previsión vigente de Open-Meteo o caché caducada sin conectividad.
- `ModelUnavailableError`: artefacto ausente, esquema incompatible o fallo en la verificación SHA-256 de sus `.joblib`.

En `main.py`, si falla la carga del artefacto real o del catálogo, `create_app()` lanza `ModelUnavailableError` y **nunca** conmuta silenciosamente a `MockPredictionService`.

---

## 3. Ingeniería y Calidad de Datos (Fases 1–2 / Hito H2)

### 3.1 Fuentes oficiales y manifiesto SHA-256
El inventario congelado en `data/manifest.csv` registra **39 ficheros crudos inmutables** (40 líneas incluyendo la cabecera `file,url,downloaded_at_utc,sha256`), todos verificados antes de construir el dataset:

- **Tráfico urbano 15 min (`datos.madrid.es`, dataset `208627-0`):** 12 archivos ZIP mensuales y sus 12 CSV extraídos (`raw/traffic/trafico_2024_01.csv` a `trafico_2024_12.csv`).
- **Catálogo de puntos de medida (`datos.madrid.es`, dataset `202468-0`):** `raw/pmed_ubicacion.csv` (`pmed_ubicacion_11-2026.csv`).
- **Meteorología horaria municipal (`datos.madrid.es`, dataset `300352-0`):** 12 CSV mensuales (`raw/weather/meteo_2024_01.csv` a `meteo_2024_12.csv`), midiendo magnitudes `81` (viento en $\text{m/s}$, convertido a $\text{km/h}$ mediante $\times 3.6$), `83` (temperatura en $^\circ\text{C}$) y `89` (precipitación en $\text{mm}$).
- **Catálogo de estaciones meteorológicas (`datos.madrid.es`, dataset `300360-0`):** `raw/estaciones_meteo.csv`.
- **Complemento histórico Open-Meteo:** `raw/open_meteo_2024_m30_centroid.json`, descargado para el centroide de la M-30 (`latitude=40.4168`, `longitude=-3.7038`, `2024-01-01` a `2024-12-31`, `timezone=UTC`).

### 3.2 Normalización de esquemas, ingesta por *chunks* y agregación horaria
Durante la integración del histórico de 2024 se resolvieron dos retos clave de ingesta documentados en el código:
1. **Normalización de cabeceras con tildes:** `data/raw/estaciones_meteo.csv` declara la columna identificadora como `CÓDIGO_CORTO` (con tilde y mayúsculas). La función `_clean_col()` de `madrid_weather.py` elimina BOM UTF-8, aplica descomposición Unicode `NFKD` para retirar diacríticos y normaliza a minúsculas (`codigo_corto`), permitiendo el mapeo uniforme frente a variantes históricas.
2. **Lectura por *chunks* y filtrado temprano `M30`:** `MadridTrafficLoader` procesa los CSV mensuales por bloques para mantener el consumo de memoria acotado, filtrando `tipo_elem == 'M30'` antes de acumular en memoria. Según `data/processed/h2_quality_report.json`:
   - Filas crudas leídas (`rows_read`): **`156,688,066`**.
   - Filas no-M30 descartadas (`rows_filtered_non_m30`): **`147,076,612`** (se retuvieron `9,611,454` filas M-30 antes de agregación y cuarentenas).
   - Registros filtrados por error (`rows_filtered_error`), negativos convertidos (`negative_values_converted`), duplicados exactos (`exact_duplicates_removed`) y duplicados conflictivos (`conflicting_duplicates_quarantined`): **`0`** en todos los casos.
3. **Convención de fin de periodo de 15 minutos:** cada marca temporal de Madrid representa el **final** del intervalo de integración; mediante `floor(t_utc - 1s)`, la lectura `08:00` se asigna a la hora `07:00` (`07:00`–`08:00`).
4. **Distribución real de `valid_15min_observations` y umbral `min_obs=2`:** antes de filtrar horas incompletas, `HourlyTrafficAggregator` registró la siguiente distribución de cuartos de hora válidos por hora y sensor:

| `valid_15min_observations` | Conteo de pares `(sensor_id, hour_utc)` | Decisión aplicada |
| :---: | ---: | :--- |
| `1` | `16,122` | Descartado (`< min_obs`) |
| `2` | `20,723` | **Incluido** (`>= 2`) |
| `3` | `34,290` | **Incluido** (`>= 2`) |
| `4` | `2,293,885` | **Incluido** (`>= 2`) |

Fijar `min_valid_15min_observations = 2` (al menos 30 minutos de lectura válida por hora) conserva `2,348,898` horas elegibles (el `99.32 %` de las `2,365,020` horas con al menos 1 lectura) y evita estimar medias horarias a partir de un único cuarto de hora aislado.

5. **Cuarentena DST (`Europe/Madrid`):** en el cambio de hora de otoño se enviaron a cuarentena **`273`** filas ambiguas incoherentes (`ambiguous_quarantined_rows`), y en el salto de primavera **`271`** filas con marcas locales inexistentes (`nonexistent_dst_quarantined_rows`).

### 3.3 Decisión meteorológica híbrida y métricas de cobertura (H2)
En la construcción del dataset histórico se adoptó una arquitectura **meteorológica híbrida**:
- **Prioridad municipal:** para `temperature_c`, `precipitation_mm` y `wind_speed_kmh`, se prioriza la estación municipal más cercana (`NearestWeatherStationResolver`) dentro de un radio máximo de `15.0 km` y tolerancia temporal de `0` minutos efectivos (`max_match_distance_minutes = 0`). La distancia media sensor–estación medida es **`1.72 km`** (`1.7212 km`).
- **Sensores fuera de radio:** exactamente **`4` sensores** (`6707`, `6711`, `6738`, `6785`) superan los `15 km` respecto a la estación municipal más cercana (`sensors_without_nearby_station`, provocando `33,823` nulos en `station_distance_km` sobre horas elegibles) y pasan a depender íntegramente de Open-Meteo.
- **Motivo del uso de Open-Meteo *Historical Forecast API*:** el *endpoint* clásico de archivo ERA5 (`/v1/archive`) **carece de la variable `visibility`** (`visibility_m`) requerida por el contrato de *features*; por ello, en `data/manifest.csv` se congeló `historical-forecast-api.open-meteo.com/v1/forecast`, que además aporta `rain_mm`, `weather_code` y cubre huecos de sensores municipales (`open_meteo_fallback_counts`: `193,720` en `temperature_c`, `1,269,564` en `precipitation_mm` y `1,419,028` en `wind_speed_kmh`). Nunca se copia `precipitation_mm` municipal en `rain_mm`.

El resultado consolidado en `data/processed/h2_quality_report.json` (`13` archivos Parquet en `data/processed/integrated_hourly`) arroja:
- **Horas de tráfico elegibles (`eligible_traffic_hours`):** `2,348,898` (`306` sensores únicos, rango `2023-12-31T23:00:00+00:00` a `2024-12-31T22:00:00+00:00`).
- **Horas con cruce meteorológico (`matched_weather_hours`):** `2,348,894` (solo `4` horas sin fuente).
- **Horas meteorológicas completas (`complete_weather_hours`):** `2,348,625` (con `273` nulos en `rain_mm`, `visibility_m` y `weather_code`; `10` en `temperature_c`; `145` en `precipitation_mm`; `161` en `wind_speed_kmh`).
- **Cobertura meteorológica final (`weather_coverage_ratio`):** **`0.999884` (`99.99 %`)** frente al mínimo exigido del `95 %` -> **Hito H2 CUMPLE**.

---

## 4. Preprocesamiento, Etiquetado y Prevención de Fuga (Fase 3 / Hito H3)

### 4.1 Partición cronológica y restricción de hardware
El entorno de ejecución local dispone de **`7.54 GiB` de RAM** (`data/processed/h6_real_audit.json`). Para entrenar todos los modelos candidatos sin desbordamiento de memoria ni *swapping* destructivo, `train_pipeline.py` define la ventana de modelado **julio–diciembre de 2024**, descartando `1,164,006` filas previas a $T_0$ y conservando `1,184,892` filas en el experimento:

| Partición | Rango UTC (`[inicio, fin)`) | Periodo local aproximado | Filas brutas en ventana | Sensores presentes | Filas tras filtrar sensores no vistos en `train` |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **`train`** | `2024-07-01T00:00Z` – `2024-11-01T00:00Z` | Jul–Oct 2024 (4 meses) | `785,570` | `281` | `785,570` |
| **`validation`** | `2024-11-01T00:00Z` – `2024-12-01T00:00Z` | Noviembre 2024 (1 mes) | `192,738` | `280` | `192,714` *(1 sensor nuevo / 24 filas excl.)* |
| **`test`** | `2024-12-01T00:00Z` – `2025-01-01T00:00Z` | Diciembre 2024 (1 mes) | `206,584` | `298` | `197,965` *(23 sensores nuevos / 8,619 filas excl.)* |

En conjunto, aparecen **`24` sensores nuevos** en noviembre y diciembre (`1` en `validation` y `23` en `test`) que no existían en `train`. Siguiendo la política antifuga y el contrato de sensores conocidos, son excluidos automáticamente antes de transformar con `TrafficFeaturePipeline`, sin reajustar codificadores ni realizar *fallbacks* globales.

### 4.2 Etiquetado de clasificación y regresión
- **`TrafficStateLabeler` (`features/targets.py`):** deriva `traffic_state` (`Int8`) directamente sobre `road_load` horario sin redondeo previo:
  - `0` (`Fluido`): $0 \le \text{road\_load} < 25$
  - `1` (`Moderado`): $25 \le \text{road\_load} < 50$
  - `2` (`Denso`): $50 \le \text{road\_load} < 75$
  - `3` (`Retención`): $75 \le \text{road\_load} \le 100$
  - `pd.NA`: nulos, no finitos o fuera de $[0, 100]$.
- **`DelayLabeler` (`features/targets.py`):** aprende una velocidad de flujo libre por sensor $v^{\text{ff}}_s = Q_{0.90}(\mathcal{V}^{\text{train}}_s)$ utilizando exclusivamente muestras con `avg_speed_kmh > 0` de `train` y exigiendo **`min_train_speed_samples = 24`**. Para un tramo de referencia $L = 1.0\text{ km}$:
  $$d_s = \max\!\left(0,\; \frac{60\,L}{v_{\text{med}}} - \frac{60\,L}{v^{\text{ff}}_s}\right) \quad [\text{min/km}]$$
  De los `281` sensores presentes en `train`, **`9` sensores** (`6702, 6703, 6787, 6788, 6809, 6810, 7124, 10173, 10297`) no alcanzan 24 lecturas válidas de velocidad en `train` y quedan excluidos de la regresión. La intersección de sensores válidos para ambas tareas (`compute_supported_sensor_ids`) fija exactamente **`272` sensores soportados** (`supported_sensor_ids` y `free_flow_speeds_kmh` en `models/m30-2024-v1/metadata.json`).

### 4.3 *Allowlist* de `TrafficFeaturePipeline` y prevención de fuga
`TrafficFeaturePipeline` transforma únicamente variables disponibles en una consulta futura, generando una matriz densa `float32` de **`304` *features*** (`feature_names` en `metadata.json`):

| Grupo de *features* | Número de columnas | Transformación y ajuste |
| :--- | ---: | :--- |
| Identificador de sensor (`sensor_id_*`) | `281` | `OneHotEncoder(handle_unknown="error")` ajustado sobre los `281` sensores de `train` (los `272` soportados en inferencia son un subconjunto estricto). |
| Variables cíclicas (`hour_sin`, `hour_cos`, `weekday_sin`, `weekday_cos`) | `4` | Proyección trigonométrica sobre hora local `Europe/Madrid` ($\sin/\cos$ de periodo 24 h y 7 días). |
| Calendario dinámico de Madrid (`is_weekend`, `is_holiday`) | `2` | `MadridCalendarFeatures`: festivos nacionales, autonómicos (2 de mayo), locales de Madrid capital (15 de mayo, 9 de noviembre), traslados a lunes y Jueves/Viernes Santo móviles mediante algoritmo gregoriano de Pascua. |
| Meteorología numérica (`temperature_c`, `precipitation_mm`, `rain_mm`, `visibility_m`, `wind_speed_kmh`) | `5` | `SimpleImputer(strategy="median")` + `StandardScaler`, ambos ajustados **solo en `train`**. |
| Código meteorológico WMO (`weather_code_*`) | `12` | `OneHotEncoder` categórico (`0, 1, 2, 3, 45, 61, 63, 80, 81, 95`, más tokens explícitos `missing` y `unknown`). |
| **Total** | **`304`** | **Sin coordenadas por defecto (`include_coordinates=False`)** |

Las columnas `intensity_vph`, `occupancy_pct`, `road_load`, `avg_speed_kmh`, `traffic_state`, `delay_minutes_per_km`, `free_flow_speed_kmh` y `v_ff` pertenecen a `FORBIDDEN_FEATURE_COLUMNS` y están estrictamente prohibidas como predictores, al igual que cualquier *lag* temporal de tráfico reciente.

---

## 5. Modelado Predictivo y Evaluación Experimental (Fase 4 / Hito H4)

### 5.1 Entrenamiento aislado en dos etapas
Para evitar que la retención de memoria *heap* de `glibc` al entrenar secuencialmente dos familias completas de modelos supere los `7.54 GiB` de RAM física, `src/one_eye_monster/models/train_pipeline.py` implementa la ejecución aislada por proceso en dos etapas:
1. `--stage classification`: ajusta `TrafficFeaturePipeline` en `train`, entrena y evalúa clasificación y persiste temporalmente en `.staging_m30-2024-v1/`.
2. `--stage regression`: carga en un nuevo proceso el `TrafficFeaturePipeline` ya ajustado, entrena y evalúa regresión sobre filas con demora finita (`train`, `190,370` en `val`, `195,535` en `test`) y consolida el artefacto final `models/m30-2024-v1/`.

### 5.2 Clasificación multiclase: validación y evaluación única en `test`
Siguiendo `CONSTITUTION.md`, los cuatro clasificadores candidatos se entrenaron con balanceo explícito mediante pesos inversos de clase calculados **solo en `train`** ($w_c = N_{\text{train}} / (K_{\text{train}} \cdot n_c)$), comparándose en `validation` (`192,714` muestras, noviembre 2024) frente al *baseline* `DummyClassifier(strategy="prior")`:

| Modelo (Clasificación) | Macro F1 (`val`) | F1 `Fluido` | F1 `Moderado` | F1 `Denso` | F1 `Retención` | Estado objetivo (`> 0.75`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `DummyClassifier (prior)` | `0.1390` | `0.5559` | `0.0000` | `0.0000` | `0.0000` | `no_cumple` |
| `RandomForestClassifier` | `0.3877` | `0.7814` | `0.2427` | `0.0716` | `0.4553` | `no_cumple` |
| `LogisticRegression` | `0.5831` | `0.7810` | `0.5562` | `0.4439` | `0.5515` | `no_cumple` |
| `XGBoost` | `0.7046` | `0.9087` | `0.6625` | `0.6007` | `0.6467` | `no_cumple` |
| **`HistGradientBoostingClassifier`** *(ganador)* | **`0.7803`** | **`0.9227`** | **`0.7494`** | **`0.6898`** | **`0.7594`** | **`cumple`** |

Tras seleccionar **`hist_gradient_boosting`** (`max_iter=150, max_depth=8, random_state=42`) sin reajustar hiperparámetros, se ejecutó la **evaluación única en `test`** (`197,965` muestras, diciembre de 2024):

- **Macro F1 en `test`:** **`0.7062`** (`0.706197`) -> **`no_cumple`** frente al objetivo `> 0.75`.

| Clase (`TrafficState`) | Precisión (`test`) | Recall (`test`) | F1-score (`test`) | Soporte (`test`) |
| :--- | ---: | ---: | ---: | ---: |
| `0` · **Fluido** | `0.9231` | `0.8511` | `0.8856` | `80,463` |
| `1` · **Moderado** | `0.6828` | `0.6532` | `0.6677` | `51,483` |
| `2` · **Denso** | `0.6479` | `0.5713` | `0.6072` | `42,539` |
| `3` · **Retención** | `0.5429` | `0.8558` | `0.6643` | `23,480` |

**Matriz de confusión $4 \times 4$ en `test`** *(filas = clase real, columnas = clase predicha)*:

| Real \ Predicho | `0` Fluido | `1` Moderado | `2` Denso | `3` Retención |
| :--- | ---: | ---: | ---: | ---: |
| **`0` Fluido** | **68,484** | 10,318 | 1,020 | 641 |
| **`1` Moderado** | 4,496 | **33,628** | 9,429 | 3,930 |
| **`2` Denso** | 844 | 5,044 | **24,301** | 12,350 |
| **`3` Retención** | 369 | 258 | 2,759 | **20,094** |

### 5.3 Análisis riguroso de la caída noviembre $\to$ diciembre en clasificación
El descenso de `Macro F1 = 0.7803` en noviembre (`validation`) a `0.7062` en diciembre (`test`) se explica por tres factores combinados y verificables:
1. **Cambio de régimen estacional en diciembre:** el conjunto de entrenamiento abarca julio–octubre (incluyendo el valle estival de julio–agosto y el retorno laboral de septiembre–octubre). Noviembre conserva una dinámica laboral muy estable, mientras que diciembre concentra el puente de la Constitución/Inmaculada, desplazamientos comerciales navideños y vacaciones escolares, alterando las curvas horarias aprendidas por cada sensor.
2. **Ausencia de *lags* contemporáneos:** el modelo MVP predice únicamente a partir de `(sensor_id, hora cíclica, calendario, meteorología)` sin incorporar el estado observado en $t-1$ o $t-24\text{ h}$, lo que limita su capacidad para absorber anomalías de demanda sostenidas durante jornadas atípicas.
3. **Efecto del balanceo inverso sobre la frontera `Denso` / `Retención`:** la matriz de confusión muestra un **recall excelente en `Retención` (`85.58 %`, `20,094 / 23,480`)**, pero la reponderación desplaza `12,350` observaciones reales de `Denso` hacia `Retención`, reduciendo la precisión de esta última a `0.5429` y penalizando tanto `Denso` (`F1 = 0.6072`) como `Retención` (`F1 = 0.6643`).

### 5.4 Regresión de demora (`min/km`): validación y evaluación única en `test`
Los regresores independientes se evaluaron en `validation` (`190,370` muestras) frente a `DummyRegressor(strategy="median")`, aplicando truncado físico $\max(0, \hat{y})$:

| Modelo (Regresión) | MAE (`val`, `min/km`) | RMSE (`val`, `min/km`) | MedAE (`val`, `min/km`) | Estado objetivo (`< 5.0`) |
| :--- | ---: | ---: | ---: | :---: |
| `DummyRegressor (median)` | `0.2143` | `1.0801` | `0.0380` | `cumple` |
| `Ridge` | `0.2876` | `1.0298` | `0.1360` | `cumple` |
| `RandomForestRegressor` | `0.2229` | `0.9409` | `0.0705` | `cumple` |
| `XGBRegressor` | `0.2041` | `0.9183` | `0.0836` | `cumple` |
| **`HistGradientBoostingRegressor`** *(ganador)* | **`0.2001`** | **`0.9081`** | **`0.0759`** | **`cumple`** |

En la **evaluación única en `test`** (`195,535` muestras, diciembre de 2024), el ganador **`hist_gradient_boosting`** obtiene:
- **`MAE = 0.1951 min/km`** (`0.195101`) -> **`cumple`** ampliamente el objetivo `< 5.0 min/km`.
- **`RMSE = 0.8050 min/km`** (`0.804962`).
- **`MedAE = 0.0793 min/km`** (`0.079269`).

### 5.5 Artefacto serializado `models/m30-2024-v1/`
El artefacto congelado ocupa **`2.70 MiB`** en disco (`2,827,913` bytes, `2.7` MB redondeados en `h6_real_audit.json`) y verifica integridad SHA-256 en cada carga mediante `ModelArtifact.load`:

| Fichero | Tamaño (bytes) | Función | SHA-256 (en `metadata.json`) |
| :--- | ---: | :--- | :--- |
| `classifier.joblib` | `2,208,392` | `HistGradientBoostingClassifier` | `0b69f2d81c6afc0001b1487dfbe7f06b9d0243a5e91922d769cfbc8a2ac4eee0` |
| `regressor.joblib` | `580,638` | `HistGradientBoostingRegressor` | `a3fb801e08e7102687e980710e21554f28e2a96df4b0ebc51777b78abea0548e` |
| `feature_pipeline.joblib` | `11,816` | `TrafficFeaturePipeline` (`304` cols) | `4ef424f59751c2409756cc7c150803852fc201b19feb2af235a2a0d483470bd2` |
| `metadata.json` | `16,357` | Metadatos, P90 y hashes | — |
| `evaluation.json` | `10,710` | Métricas `val` y `test` | — |

---

## 6. Interfaz TUI, Integración y Auditoría de Rendimiento (Fases 5–6 / Hitos H5–H6)

### 6.1 Interfaz `OneEyeMonsterApp` y modos de ejecución
`OneEyeMonsterApp` (`src/one_eye_monster/tui/app.py`) proporciona una pantalla única en Textual/Rich con:
- Selector de sensor M-30 (`Select` con los `272` sensores soportados en modo real o el catálogo simulado en `--demo`).
- Campos de rango semiabierto `[Start, End)` en `Europe/Madrid`, distancia de tramo en km (`DEFAULT_SEGMENT_DISTANCE_KM = 5.0` para mostrar `+X.X min`) y acción `Run Forecast` (`Ctrl+R`).
- Tabla `DataTable` con 8 columnas (`Local Time (Madrid)`, `State`, `Free Flow`, `Moderate`, `Heavy`, `Congested`, `Delay (+min)`, `Weather / Warnings`) y codificación cromática (`green`, `yellow`, `dark_orange`, `red`). *(Nota: las etiquetas visibles de la TUI están redactadas en inglés como mapeo directo de `TrafficState`.)*
- Paneles dedicados `#error-panel` (errores `PredictionError` sin borrar el formulario) y `#warnings-panel` (avisos por variables meteorológicas ausentes imputadas por el modelo).

### 6.2 Caché `FileWeatherCache` y prueba E2E real con Open-Meteo
Toda consulta meteorológica atraviesa `FileWeatherCache` (`src/one_eye_monster/data/weather_cache.py`), que realiza escritura atómica en disco por ubicación, día UTC y tipo de petición:
- `archive`: histórico cerrado sin caducidad.
- `forecast`: previsión con **TTL de 15 minutos** (`DEFAULT_FORECAST_TTL_MINUTES = 15`); si expira sin red, lanza `WeatherUnavailableError` sin reutilizar previsiones caducadas.

La integración real se verificó mediante consulta en vivo contra Open-Meteo Forecast para el sensor **`3488` (`PM10712`)** (`lat=40.421757`, `lon=-3.659420`), quedando las respuestas horarias persistidas en `data/cache/open_meteo/forecast/`, junto con los tests E2E offline de la TUI en `tests/test_e2e_and_performance.py`.

### 6.3 Auditoría de rendimiento H6 sobre el artefacto real `m30-2024-v1`
Mientras `docs/INFORME_RENDIMIENTO_H6.md` documentaba una línea base preliminar sobre un artefacto sintético E2E (`p95 = 20.43 ms`, `RSS = 276.4 MB`), la auditoría definitiva sobre el artefacto real **`m30-2024-v1`** quedó registrada en `data/processed/h6_real_audit.json` bajo el protocolo estricto H6 (carga única en memoria, caché meteorológica pre-cargada para 24 horas del sensor `3488` en ventana `2026-12-10 16:00` – `2026-12-11 16:00`, red HTTP bloqueada y `30` repeticiones consecutivas sin caché de predicción):

- **Entorno de auditoría:** Linux `5.15.153.1-microsoft-standard-WSL2 (x86_64)`, CPU 16 hilos, **`7.54 GiB` RAM**, Python `3.12.3`, `pandas 3.1.2`, `scikit-learn 1.10.0`, `xgboost 3.4.1`, `textual 8.2.8`.

| Métrica H6 (artefacto real `m30-2024-v1`) | Valor medido | Objetivo H6 | Estado |
| :--- | ---: | :---: | :---: |
| **Latencia p50 (mediana)** | `20.67 ms` | — | — |
| **Latencia media** | `22.04 ms` | — | — |
| **Latencia p95** | **`31.76 ms`** | `< 1000 ms` (`< 1 s`) | **CUMPLE** |
| **Latencia máxima** | `34.14 ms` | — | — |
| **Pico de memoria RSS** | **`239.78 MB`** | `< 4000 MB` (`< 4 GB`) | **CUMPLE** |

### 6.4 Verificación de calidad y pruebas automatizadas
Al cierre del proyecto, la verificación completa del repositorio con el entorno virtual del proyecto (`.venv`) supera el 100 % de las comprobaciones:
- **`.venv/bin/pytest -q`:** **`104 passed`** (tests unitarios de ingesta/DST/caché, calendario, antifuga, aislamiento AST por capas, contrato real/mock, TUI, E2E offline y auditoría H6).
- **`.venv/bin/ruff check .`:** **`All checks passed!`** sin advertencias ni infracciones de estilo.

---

## 7. Riesgos, Limitaciones y Trabajo Futuro

1. **Sesgo de fuente meteorológica:** los modelos se entrenaron combinando observaciones municipales prioritarias (temperatura, precipitación, viento) y *Historical Forecast* de Open-Meteo (`rain_mm`, `visibility_m`, `weather_code` y huecos), mientras que en inferencia futura se consume exclusivamente **Open-Meteo Forecast**, cuyas distribuciones puntuales pueden diferir ligeramente de las estaciones municipales.
2. **Estacionalidad incompleta y efecto diciembre:** entrenar solo con julio–octubre de 2024 (decisión impuesta por el límite de `7.54 GiB` de RAM) deja fuera invierno y primavera; como refleja el `Macro F1 = 0.7062` en diciembre, la estacionalidad navideña degrada la frontera entre `Denso` y `Retención`.
3. **Ausencia de *lags* recientes en el MVP:** no incluir mediciones recientes ($t-1$, $t-24\text{ h}$) simplifica la consulta a cualquier horizonte futuro de previsión, pero impide capturar congestiones anómalas ya en curso o incidentes prolongados.
4. **Cobertura parcial de sensores nuevos o sin velocidad:** quedan excluidos `24` sensores aparecidos en noviembre/diciembre tras `train` y `9` sensores de `train` sin al menos `24` muestras válidas de `avg_speed_kmh`, operando el servicio sobre `272` sensores validados de los `306` existentes en el año.
5. **Demora puntual frente a ruta completa:** `delay_minutes_per_km` estima el retraso relativo en un punto de medida respecto a su P90 histórico sobre $L = 1\text{ km}$; multiplicar por la longitud del tramo en la TUI es una aproximación lineal local y no modela colas entre enlaces ni intersecciones.

### Líneas de trabajo futuro
- **Reentrenamiento anual completo:** ejecutar el *pipeline* sobre los 12–24 meses completos de histórico en una máquina con $\ge 16\text{ GiB}$ de RAM (o mediante muestreo estratificado / entrenamiento *out-of-core*) para cubrir todas las estaciones del año.
- **Calibración de probabilidades y ajuste de umbrales de decisión:** aplicar calibración isotónica o ajuste de umbrales sobre `validation` para reducir falsos positivos de `Denso` $\to$ `Retención` sin sacrificar la detección de retenciones críticas.
- **Incorporación opcional de *lags* con degradación elegante:** añadir variables autorregresivas cuando el horizonte solicitado sea a muy corto plazo (1–3 horas) y existan lecturas en tiempo real de Madrid, manteniendo el modelo base sin *lags* como respaldo para horizontes de varios días.
- **Refresco periódico automatizado:** re-entrenar el artefacto mensualmente para incorporar los `24` sensores recientes y actualizar los percentiles P90 de flujo libre.
