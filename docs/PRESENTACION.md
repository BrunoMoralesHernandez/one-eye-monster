# Presentación Final — O.N.E. E.Y.E. M.O.N.S.T.E.R.

**Guion y diapositivas estructuradas para defensa oral (Tarea 7.3)**  
**Duración estimada:** 15 minutos (12 min de exposición + 3 min de demostración en vivo)  
**Artefacto evaluado:** `models/m30-2024-v1/` | **Fecha:** Diciembre de 2026

---

## Reparto de exposición entre integrantes

| Integrante | Rol en el proyecto | Bloque asignado | Diapositivas | Tiempo estimado |
| :--- | :--- | :--- | :---: | :---: |
| **F. Gabriel Ruiz** | Software / Arquitectura / TUI | Problema, Arquitectura AST, Contratos DTO y TUI | `1–4, 12` | ~4 min |
| **Bruno Morales** | Datos / Ingesta / Meteorología | Fuentes, Limpieza M-30, DST, Clima Híbrido H2 y Cierre | `5–7, 14` | ~4 min |
| **Adriel Reyes** | IA / *Features* / Modelado / H6 | *Split* sin fuga, *Features*, Modelos H4 y Rendimiento H6 | `8–11, 13` | ~4 min |
| **Equipo completo** | Demo en vivo | Ejecución `--demo`, modo real (`3488`) y errores/avisos | `Anexo` | ~3 min |

---

## Diapositiva 1 — Portada y Presentación del Proyecto
**Ponente:** F. Gabriel Ruiz *(apertura)* · **Tiempo:** 0:30

# O.N.E. E.Y.E. M.O.N.S.T.E.R.
### *Observational Network Engine for Estimating Yield & Evaluating Mobility Over Nationwide Spatial Traffic & Environmental Resources*

- **Objetivo:** Predicción horaria local de **estado del tráfico** y **demora (`min/km`)** en sensores de la **M-30 de Madrid**, integrando aforos municipales con meteorología híbrida.
- **Formato:** Aplicación de consola (**TUI** en Textual / Rich), **100 % local**, sin servidores web ni bases de datos externas.
- **Equipo:**
  - **F. Gabriel Ruiz** — Arquitectura Modular, Contratos y TUI
  - **Bruno Morales** — Ingeniería de Datos y Meteorología Híbrida
  - **Adriel Reyes** — *Feature Engineering*, Modelado IA y Auditoría H6
- **Versión del modelo:** `m30-2024-v1` (`272` sensores M-30 soportados).

> **Nota de orador (F. Gabriel Ruiz):** Presentar el acrónimo, el enfoque en la M-30 de Madrid y el reparto en tres bloques: arquitectura y TUI, datos e integración meteorológica, y núcleo de IA con su auditoría de rendimiento y transparencia en resultados.

---

## Diapositiva 2 — Problema, Alcance MVP y Principios (`CONSTITUTION.md`)
**Ponente:** F. Gabriel Ruiz · **Tiempo:** 0:50

### ¿Qué resuelve el MVP?
Dado un **sensor M-30 conocido**, una **fecha** y una **franja horaria futura**:
1. Estado del tráfico: `Fluido`, `Moderado`, `Denso` o `Retención`.
2. Probabilidades asociadas a las 4 clases.
3. Demora adicional estimada en **`min/km`** ($L = 1.0\text{ km}$).
4. Variables meteorológicas empleadas y avisos explícitos de calidad.

### Reglas inviolables (`docs/CONSTITUTION.md`)
| Principio | Decisión técnica aplicada |
| :--- | :--- |
| **Autosuficiencia local** | TUI en Python sin FastAPI/Flask/Django ni BD externa. |
| **Prioridad *core-first*** | Núcleo H2–H4 validado antes del acabado visual H5–H6. |
| **Cero *data leakage*** | Ajustes (`fit`) y balanceo estrictamente sobre `train`. |
| **Inmutabilidad y caché** | Crudos protegidos por SHA-256 (`data/manifest.csv`) + caché en disco. |

> **Nota de orador (F. Gabriel Ruiz):** Aclarar explícitamente lo que queda fuera del MVP (no hay microsimulación vehicular, control semafórico ni enrutamiento origen-destino).

---

## Diapositiva 3 — Arquitectura Modular y Aislamiento Verificado por AST
**Ponente:** F. Gabriel Ruiz · **Tiempo:** 0:55

```mermaid
flowchart LR
    DATA["data/<br/>Ingesta por chunks, catálogo,<br/>clima Madrid, OpenMeteoClient,<br/>FileWeatherCache, Parquet"] --> FEAT["features/<br/>Split cronológico,<br/>TrafficStateLabeler, DelayLabeler,<br/>TrafficFeaturePipeline"]
    FEAT --> MOD["models/<br/>CongestionTrainer, DelayTrainer,<br/>ModelArtifact (SHA-256),<br/>TrafficPredictor, TrafficPredictionService"]
    MOD -- "Solo contracts, errors<br/>y request_validation" --> TUI["tui/<br/>OneEyeMonsterApp<br/>MockPredictionService"]
    MAIN["main.py<br/>Composición única"] --> MOD
    MAIN --> TUI
```

### Garantía automática: `tests/models/test_layer_isolation.py`
- Inspección estática mediante **AST** en cada ejecución de `pytest`:
  - `tui/` no puede importar `pandas`, `numpy`, `sklearn`, `xgboost`, `joblib`, red, `data/`, `features/` ni `models.service`.
  - `models/inference.py` es inferencia pura (sin red, disco, `pathlib`, `zoneinfo` ni TUI).
  - `data/` y `features/` nunca importan de `models/` ni de `tui/`.

> **Nota de orador (F. Gabriel Ruiz):** Destacar que el desacoplamiento no es solo un diagrama en papel: está blindado mediante tests estáticos AST que impiden regresiones de arquitectura.

---

## Diapositiva 4 — Contratos DTO y Política de Errores Sin *Fallback* Silencioso
**Ponente:** F. Gabriel Ruiz · **Tiempo:** 0:45

### Contrato único `PredictionService` (`models/contracts.py`)
```python
ForecastRequest(sensor_id, start_at, end_at)   # [start_at, end_at) con TZ obligatoria
ForecastPoint(timestamp, traffic_state, state_probabilities,
              delay_minutes_per_km, weather_summary, warnings)
ForecastResult(sensor_id, sensor_name, points, generated_at, model_version)
```

### Jerarquía `PredictionError` (`models/errors.py`)
| Excepción | Causa detectada | Comportamiento en TUI / `main.py` |
| :--- | :--- | :--- |
| `InvalidForecastRequestError` | Fecha pasada, invertida, sin hora en punto o salto DST inexistente | Muestra banner de error conservando el formulario |
| `UnknownSensorError` | Sensor inexistente o fuera de los `272` soportados | Rechazo explícito sin predicción inventada |
| `WeatherUnavailableError` | Sin previsión vigente en Open-Meteo / caché expirada | Error claro; nunca usa previsiones caducadas |
| `ModelUnavailableError` | Artefacto ausente o SHA-256 inválido al arrancar | Falla al inicio; **nunca** conmuta a `--demo` en silencio |

> **Nota de orador (F. Gabriel Ruiz):** Subrayar que la TUI consume exactamente el mismo protocolo `PredictionService` tanto en `--demo` (`MockPredictionService`) como con `TrafficPredictionService`.

---

## Diapositiva 5 — Fuentes Oficiales e Ingesta Masiva de Tráfico
**Ponente:** Bruno Morales · **Tiempo:** 0:55

### Fuentes congeladas e integridad (`data/manifest.csv`)
- **39 ficheros crudos inmutables** verificados por SHA-256:
  - **Tráfico 15 min (`datos.madrid.es`, `208627-0`):** 12 ZIP + 12 CSV mensuales de 2024.
  - **Catálogo M-30 (`202468-0`):** `pmed_ubicacion.csv`.
  - **Meteorología municipal (`300352-0` + `300360-0`):** 12 CSV mensuales + `estaciones_meteo.csv`.
  - **Open-Meteo centroide M-30:** `open_meteo_2024_m30_centroid.json`.

### Retos resueltos en ingesta (`MadridTrafficLoader` / `MadridWeatherLoader`)
| Reto real en los CSV de Madrid | Solución implementada | Cifra verificada (`h2_quality_report.json`) |
| :--- | :--- | ---: |
| Volumen masivo de red completa | Lectura por *chunks* + filtro temprano `tipo_elem == 'M30'` | `156,688,066` filas leídas (`147,076,612` no-M30 descartadas) |
| Cabeceras con tildes (`CÓDIGO_CORTO`) | `_clean_col()` con normalización Unicode `NFKD` sin BOM | 100 % estaciones mapeadas |
| Calidad y duplicados | Filtro `error == 'N'` y deduplicación determinista | `0` errores residuales / `0` duplicados conflictivos |

> **Nota de orador (Bruno Morales):** Explicar cómo el filtrado temprano por *chunks* permitió procesar más de 156 millones de filas crudas en hardware estándar de 7.54 GiB de RAM.

---

## Diapositiva 6 — Calidad Temporal: Fin de Periodo, `min_obs=2` y Cuarentena DST
**Ponente:** Bruno Morales · **Tiempo:** 0:50

### Reglas temporales en `HourlyTrafficAggregator`
1. **Convención fin-de-periodo (15 min):** `floor(t_utc - 1s)` $\rightarrow$ la lectura `08:00` corresponde a la hora `07:00`.
2. **Cuarentena DST (`Europe/Madrid`):**
   - `273` filas ambiguas incoherentes en cambio de otoño enviadas a cuarentena.
   - `271` filas inexistentes en cambio de primavera enviadas a cuarentena.
3. **Justificación empírica de `min_valid_15min_observations = 2`:**

| Lecturas válidas en la hora | Pares `(sensor_id, hour_utc)` | Decisión |
| :---: | ---: | :--- |
| `1` cuarto de hora | `16,122` | Descartado (solo 15 min) |
| `2` cuartos de hora | `20,723` | **Incluido** ($\ge 30\text{ min}$) |
| `3` cuartos de hora | `34,290` | **Incluido** ($\ge 45\text{ min}$) |
| `4` cuartos de hora | `2,293,885` | **Incluido** (hora completa) |

> **Nota de orador (Bruno Morales):** Recalcar que las decisiones sobre cuartos de hora mínimos y zonas horarias (`hour_utc` vs `local_datetime`) se basaron en los conteos reales del dataset y tests específicos de cambio de hora.

---

## Diapositiva 7 — Meteorología Híbrida y Cobertura Hito H2 (`99.99 %`)
**Ponente:** Bruno Morales · **Tiempo:** 0:55

### Estrategia híbrida municipal + Open-Meteo
- **Prioridad municipal (`temperature_c`, `precipitation_mm`, `wind_speed_kmh`):** cruce espacial por distancia Haversine con estación más cercana ($\le 15\text{ km}$, distancia media **`1.72 km`**) y tolerancia temporal efectiva de `0` min.
- **4 sensores sin estación municipal $\le 15\text{ km}$:** `6707, 6711, 6738, 6785` $\rightarrow$ cubiertos por Open-Meteo.
- **¿Por qué *Historical Forecast API* y no ERA5 Archive?** El archivo ERA5 clásico carecía de **`visibility`** (`visibility_m`). Además aporta `rain_mm`, `weather_code` y cubre huecos municipales (`temperature_c`: `193,720`; `precipitation_mm`: `1,269,564`; `wind_speed_kmh`: `1,419,028`) sin mezclar silenciosamente `precipitation_mm` con `rain_mm`.

### Balance Hito H2 (`data/processed/h2_quality_report.json`)
| Métrica H2 | Resultado | Objetivo | Estado |
| :--- | ---: | :---: | :---: |
| Horas elegibles / Sensores / Ficheros Parquet | `2,348,898` / `306` / `13` | — | — |
| Horas meteorológicas completas | `2,348,625` | — | — |
| **Cobertura meteorológica** | **`99.99 %`** (`0.999884`) | $\ge 95.0\ \%$ | **CUMPLE** |

> **Nota de orador (Bruno Morales):** Cerrar el bloque de datos destacando el 99.99 % de cobertura verificable y la trazabilidad completa por campo (`weather_source`, `station_distance_km`).

---

## Diapositiva 8 — Ventana de Modelado, Etiquetado y Prevención de Fuga (H3)
**Ponente:** Adriel Reyes · **Tiempo:** 0:55

### Partición cronológica estricta (`Jul–Dic 2024` por límite `7.54 GiB` RAM)
| Partición | Ventana UTC | Filas brutas | Sensores | Filas válidas en evaluación |
| :--- | :--- | ---: | ---: | ---: |
| **`train`** | `2024-07-01Z` – `2024-11-01Z` | `785,570` | `281` | `785,570` *(P90 y pipeline ajustados aquí)* |
| **`validation`** | `2024-11-01Z` – `2024-12-01Z` | `192,738` | `280` | `192,714` *(excl. `1` sensor nuevo / `24` filas)* |
| **`test`** | `2024-12-01Z` – `2025-01-01Z` | `206,584` | `298` | `197,965` *(excl. `23` sensores nuevos / `8,619` filas)* |

- **Exclusión limpia sin fuga:** **`24` sensores nuevos** en Nov/Dic no vistos en `train` se excluyen automáticamente.

### Definición de etiquetas (`features/targets.py`)
- **`TrafficStateLabeler` (`road_load`):** `Fluido (<25)`, `Moderado (25–49)`, `Denso (50–74)`, `Retención (>=75)`.
- **`DelayLabeler` ($L = 1\text{ km}$, `min_train_speed_samples = 24`):** $d_s = \max(0, 60/v_{\text{med}} - 60/Q_{0.90}(\mathcal{V}^{\text{train}}_s))$ en **`min/km`**.
  - Excluye `9` sensores en `train` sin 24 lecturas de velocidad $\rightarrow$ **`272` sensores soportados** (`supported_sensor_ids`).

> **Nota de orador (Adriel Reyes):** Justificar la ventana Jul–Dic 2024 por la restricción física de 7.54 GiB de RAM y remarcar que la partición ocurre antes de cualquier cálculo de P90 o imputación.

---

## Diapositiva 9 — Ingeniería de Características (`TrafficFeaturePipeline`)
**Ponente:** Adriel Reyes · **Tiempo:** 0:45

### *Allowlist* estricta de `304` *features* (`float32`)
| Bloque | Columnas | Tratamiento antifuga (solo `fit` en `train`) |
| :--- | ---: | :--- |
| `sensor_id_*` | `281` | `OneHotEncoder(handle_unknown="error")` |
| Cíclicas (`hour`, `weekday`) | `4` | $\sin/\cos$ sobre `Europe/Madrid` (continuidad 23:00–00:00) |
| Calendario dinámico Madrid | `2` | `is_weekend`, `is_holiday` (incl. Semana Santa móvil y festivos locales) |
| Clima numérico (`5` vars.) | `5` | `SimpleImputer(median)` + `StandardScaler` |
| `weather_code_*` (WMO) | `12` | `OneHotEncoder` categórico (`10` códigos + `missing` + `unknown`) |

### Prohibiciones estrictas (`FORBIDDEN_FEATURE_COLUMNS`)
- **Nunca** entran `intensity_vph`, `occupancy_pct`, `road_load`, `avg_speed_kmh`, `v_ff` ni *lags* temporales recientes.
- Garantiza que el mismo `feature_pipeline.joblib` sirva de forma idéntica para evaluación histórica y consulta futura.

> **Nota de orador (Adriel Reyes):** Explicar brevemente por qué `feature_names` tiene 281 columnas `sensor_id_*` (todos los de `train`) mientras `supported_sensor_ids` tiene 272 (intersección con `DelayLabeler >= 24` velocidades).

---

## Diapositiva 10 — Modelado de Clasificación Multiclase (Hito H4)
**Ponente:** Adriel Reyes · **Tiempo:** 0:55

### Entrenamiento en 2 etapas (`--stage classification` / `--stage regression`) y balanceo en `train`
- Pesos inversos $w_c = N_{\text{train}} / (K_{\text{train}} \cdot n_c)$ aplicados exclusivamente en `train`.

| Modelo en `validation` (`192,714` muestras) | Macro F1 | F1 `Retención` | Estado (`> 0.75`) |
| :--- | ---: | ---: | :---: |
| `DummyClassifier (prior)` | `0.1390` | `0.0000` | `no_cumple` |
| `RandomForestClassifier` | `0.3877` | `0.4553` | `no_cumple` |
| `LogisticRegression` | `0.5831` | `0.5515` | `no_cumple` |
| `XGBoost` | `0.7046` | `0.6467` | `no_cumple` |
| **`HistGradientBoostingClassifier`** *(seleccionado)* | **`0.7803`** | **`0.7594`** | **`cumple`** |

### Evaluación única en `test` (`197,965` muestras, dic 2024): **`Macro F1 = 0.7062`** (`no_cumple`)
| Real \ Predicho | `Fluido` (`F1=0.8856`) | `Moderado` (`F1=0.6677`) | `Denso` (`F1=0.6072`) | `Retención` (`F1=0.6643`, rec `85.58 %`) |
| :--- | ---: | ---: | ---: | ---: |
| **`Fluido`** (`80,463`) | **68,484** | 10,318 | 1,020 | 641 |
| **`Moderado`** (`51,483`) | 4,496 | **33,628** | 9,429 | 3,930 |
| **`Denso`** (`42,539`) | 844 | 5,044 | **24,301** | 12,350 |
| **`Retención`** (`23,480`) | 369 | 258 | 2,759 | **20,094** |

> **Nota de orador (Adriel Reyes):** Presentar con rigor y honestidad el `0.7803` en validación frente al `0.7062` en test, destacando el recall de `85.58 %` en `Retención` y la confusión principal de `Denso` hacia `Retención` (`12,350`).

---

## Diapositiva 11 — Análisis de Desviación en Clasificación y Regresión de Demora
**Ponente:** Adriel Reyes · **Tiempo:** 0:50

### ¿Por qué baja `Macro F1` de noviembre (`0.7803`) a diciembre (`0.7062`)?
1. **Estacionalidad atípica de diciembre:** `train` cubre julio–octubre y `validation` noviembre; diciembre introduce puente de la Constitución/Inmaculada, tráfico comercial y vacaciones navideñas.
2. **Sin *lags* contemporáneos:** el MVP predice con calendario + clima + sensor sin conocer la congestión de la hora anterior.
3. **Sesgo del balanceo inverso:** maximiza la detección de `Retención` (`85.58 %` recall) a costa de sobre-clasificar `Denso` como `Retención` (precisión `54.29 %`).

### Regresión de demora (`min/km`): **H4 Regresión CUMPLE**
| Modelo | MAE `val` (`190,370`) | MAE `test` (`195,535`) | RMSE `test` | MedAE `test` | Estado (`< 5.0`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `DummyRegressor (median)` | `0.2143` | — | — | — | `cumple` |
| `Ridge` / `RandomForest` / `XGBoost` | `0.2876` / `0.2229` / `0.2041` | — | — | — | `cumple` |
| **`HistGradientBoostingRegressor`** | **`0.2001`** | **`0.1951 min/km`** | `0.8050` | `0.0793` | **`CUMPLE`** |

- **Artefacto `models/m30-2024-v1/`:** **`2.70 MiB`** en disco (`5` ficheros con verificación SHA-256).

> **Nota de orador (Adriel Reyes):** Contrastar la transparencia de reportar `no_cumple` en clasificación test sin tocar hiperparámetros contra `test`, frente al excelente error en regresión (`0.1951 min/km` frente a un margen de `5.0`).

---

## Diapositiva 12 — Interfaz TUI (`OneEyeMonsterApp`) y Caché Meteorológica
**Ponente:** F. Gabriel Ruiz · **Tiempo:** 0:45

### Flujo visual en terminal (Textual + Rich)
- **Pantalla única:** selector `M-30 Sensor` (`272` sensores), rango `[Start, End)` en `Europe/Madrid`, `M-30 Distance (km)` (`5 km` por defecto) y botón `Run Forecast` (`Ctrl+R`).
- **Tabla horaria (8 columnas):** `Local Time (Madrid)`, `State` (codificado por color), probabilidades (`Free Flow`, `Moderate`, `Heavy`, `Congested`), `Delay (+min)` y `Weather / Warnings`.
- **Caché `FileWeatherCache`:**
  - Escritura atómica JSON por ubicación y día UTC.
  - `forecast` con **TTL de 15 minutos**; si caduca sin red, informa con `WeatherUnavailableError`.
- **Dos modos explícitos:** `--demo` (`MockPredictionService` sin modelo ni red) y modo real (`models/m30-2024-v1/` + Open-Meteo Forecast).

> **Nota de orador (F. Gabriel Ruiz):** Mostrar cómo la TUI calcula `+X.X min` multiplicando `delay_minutes_per_km` por la distancia introducida, manteniendo el cálculo del modelo desacoplado de la vista.

---

## Diapositiva 13 — Auditoría de Rendimiento H6 y Calidad del Software
**Ponente:** Adriel Reyes · **Tiempo:** 0:45

### Auditoría H6 sobre el artefacto real `m30-2024-v1` (`data/processed/h6_real_audit.json`)
- **Escenario:** sensor **`3488` (`PM10712`)**, ventana `2026-12-10 16:00` – `2026-12-11 16:00` (`24 h` cacheadas), red HTTP bloqueada, `30` repeticiones consecutivas en WSL2 (`7.54 GiB` RAM, Python `3.12.3`).

| Métrica H6 | Valor medido | Umbral objetivo | Estado |
| :--- | ---: | :---: | :---: |
| Latencia `p50` / media | `20.67 ms` / `22.04 ms` | — | — |
| **Latencia `p95`** *(máx. `34.14 ms`)* | **`31.76 ms`** | `< 1000 ms` (`< 1 s`) | **CUMPLE** |
| **Pico de memoria RSS** | **`239.78 MB`** | `< 4000 MB` (`< 4 GB`) | **CUMPLE** |

### Verificación automática de calidad
- **`.venv/bin/pytest -q`:** **`104 passed`** (unitarios, DST, antifuga, AST de capas, contrato, E2E TUI offline y H6).
- **`.venv/bin/ruff check .`:** **`All checks passed!`** (0 errores de estilo).

> **Nota de orador (Adriel Reyes):** Resaltar que 24 predicciones completas (clasificación + probabilidades + regresión + calendario) se ejecutan en apenas ~21–32 ms y bajo 240 MB de RAM.

---

## Diapositiva 14 — Riesgos, Limitaciones, Trabajo Futuro y Conclusiones
**Ponente:** Bruno Morales · **Tiempo:** 0:55

### Limitaciones documentadas del MVP
- **Sesgo de fuente climática:** entrenamiento con prioridad municipal + *Historical Forecast*, frente a Open-Meteo *Forecast* en inferencia.
- **Ventana parcial (Jul–Dic 2024):** ausencia de invierno/primavera completos en `train` (condicionado por `7.54 GiB` RAM) y de *lags* recientes.
- **Sensores excluidos:** `24` sensores nuevos en Nov/Dic y `9` sin 24 muestras de velocidad (`272/306` soportados).
- **Demora puntual:** `min/km` derivado de `vmed` respecto a P90, no tiempo de ruta origen-destino.

### Líneas de trabajo futuro y cierre
1. Reentrenamiento con año completo ($\ge 16\text{ GiB}$ RAM) e incorporación periódica de nuevos sensores.
2. Calibración de probabilidades y ajuste de umbrales en `validation` para elevar `Macro F1` en diciembre por encima de `0.75`.
3. *Lags* a muy corto plazo (1–3 h) con degradación elegante al modelo base en horizontes largos.

> **Nota de orador (Bruno Morales):** Concluir resumiendo el cumplimiento de H1–H3, H5–H6 y regresión H4, así como la honestidad técnica en clasificación `test`, dando paso a la demostración en vivo.

---

## Anexo — Guion Cronometrado de Demostración en Vivo (3:00 min)

### Preparación previa (antes de la defensa)
Verificar entorno limpio y caché/artefacto disponibles desde la raíz del repositorio:
```bash
source .venv/bin/activate
pytest -q && ruff check .
```
*(Resultado esperado: `104 passed`, `All checks passed!`.)*

---

### Minuto 0:00 – 0:45 · Modo `--demo` y aislamiento sin artefacto (F. Gabriel Ruiz)
1. Mostrar arranque instantáneo sin modelo ni red mediante `--demo`:
   ```bash
   .venv/bin/python -m src.one_eye_monster.main --demo
   ```
2. Seleccionar un sensor de demostración, rango futuro válido (ej. `24 h`) y pulsar `Run Forecast` (`Ctrl+R`). Señalar la tabla cromática (`Free Flow` / `Moderate` / `Heavy` / `Congested`), probabilidades, `+X.X min` y avisos. Cerrar con `Ctrl+Q`.
3. *(Opcional rápido si se quiere demostrar política anti-fallback)*: apuntar `--model-dir` a una ruta inexistente para confirmar el fallo explícito `ModelUnavailableError` sin volver a `--demo`.

---

### Minuto 0:45 – 2:00 · Modo real con `m30-2024-v1` y sensor `3488` (Bruno Morales + Adriel Reyes)
1. Arrancar la TUI conectada al artefacto entrenado real y al catálogo oficial:
   ```bash
   .venv/bin/python -m src.one_eye_monster.main \
     --model-dir models/m30-2024-v1 \
     --sensor-catalog data/raw/pmed_ubicacion.csv \
     --weather-cache-dir data/cache/open_meteo
   ```
2. **Consulta real en directo:**
   - **M-30 Sensor:** `3488 — PM10712`
   - **Start [inclusive, Madrid]:** hora futura en punto dentro del horizonte Open-Meteo (p. ej. próxima hora en punto `YYYY-MM-DD HH:00`)
   - **End [exclusive, Madrid]:** `+24` horas respecto a `Start`
   - **M-30 Distance (km):** `5`
   - Pulsar **`Run Forecast`** (`Ctrl+R`).
3. **Verificación esperada:**
   - Si las horas no estaban cacheadas o el TTL de `15 min` expiró, primera llamada descarga de Open-Meteo Forecast y persiste en `data/cache/open_meteo/forecast/`.
   - Segunda consulta sobre la misma ventana responde desde caché local en **`~20–32 ms`** (`p95 = 31.76 ms` medido en H6).
   - La cabecera muestra `Sensor: 3488 — PM10712 | Segment: 5 km | Model: m30-2024-v1`.

---

### Minuto 2:00 – 3:00 · Validación de errores y cierre técnico (Adriel Reyes + F. Gabriel Ruiz)
1. **Prueba de error temporal (`InvalidForecastRequestError`):** introducir `End` anterior o igual a `Start` (o minutos `:30` en lugar de `:00`) y pulsar `Ctrl+R`.
   - Confirmar que `#error-panel` muestra el mensaje descriptivo **sin borrar los campos del formulario**.
2. **Prueba de caché/clima (`WeatherUnavailableError` o aviso `warnings`):** consultar una fecha lejana fuera del horizonte de Open-Meteo Forecast (ej. `+30 días`) para comprobar el rechazo explícito sin inventar datos meteorológicos.
3. Cerrar la aplicación con `Ctrl+Q` y abrir turno de preguntas.
