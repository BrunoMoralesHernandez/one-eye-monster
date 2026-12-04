# O.N.E. E.Y.E. M.O.N.S.T.E.R.

*Observational Network Engine for Estimating Yield & Evaluating Mobility Over Nationwide Spatial Traffic & Environmental Resources*

Aplicación modular de consola (TUI) en Python para predecir el **estado del tráfico** (`Fluido`, `Moderado`, `Denso`, `Retención`) y estimar la **demora adicional por kilómetro (`min/km`)** en sensores de la **M-30 de Madrid**, cruzando el histórico oficial de tráfico municipal con meteorología híbrida (estaciones municipales de Madrid + Open-Meteo).

La aplicación funciona **100 % en local desde la terminal**, sin servidores web ni bases de datos externas.

---

## 1. Arquitectura y estructura del repositorio

```text
one-eye-monster/
├── data/                         # Datasets crudos inmutables, caché y Parquet procesado (ignorado en git)
├── docs/                         # Plan técnico, constitución, cronograma, specs 001–005 e informe H6
│   ├── CONSTITUTION.md
│   ├── PLAN.md
│   ├── PlanificaciónCronograma.md
│   ├── INFORME_RENDIMIENTO_H6.md
│   └── specs/
├── models/                       # Artefactos de modelos versionados (.joblib + metadata/evaluation JSON)
├── src/
│   └── one_eye_monster/
│       ├── data/                 # Ingesta por chunks, catálogo M30, agregación, clima, caché y Parquet
│       ├── features/             # División cronológica, etiquetas, ciclos, calendario Madrid y pipeline
│       ├── models/               # Contratos, errores, validación, entrenamiento, artefacto, inferencia y servicio
│       ├── tui/                  # Interfaz Textual/Rich desacoplada y MockPredictionService
│       └── main.py               # Composición única de dependencias y arranque CLI
└── tests/                        # Suite de tests unitarios, contrato, antifuga, E2E y rendimiento
```

**Desacoplamiento estricto:** `tui/` solo importa contratos, errores y validación de `models/`; nunca importa `models.service`, `data/`, `features/`, `models.inference` ni `pandas`.

---

## 2. Instalación limpia

Requisitos: **Python 3.10+** (probado en Python 3.11).

```bash
# 1. Crear y activar el entorno virtual
python3 -m venv .venv
source .venv/bin/activate

# 2. Instalar el paquete y dependencias de desarrollo
pip install -e ".[dev]"
```

Dependencias principales: `pandas`, `numpy`, `pyarrow`, `scikit-learn`, `xgboost`, `rich`, `textual`.  
Herramientas de calidad: `pytest`, `ruff`.

---

## 3. Comandos de ejecución

### Arrancar la TUI en modo demostración (sin modelo entrenado ni red)

```bash
python -m src.one_eye_monster.main --demo
```

### Arrancar la TUI con un artefacto real entrenado

```bash
python -m src.one_eye_monster.main \
  --model-dir models/<model_version> \
  --sensor-catalog data/raw/pmed_ubicacion.csv \
  --weather-cache-dir data/cache/open_meteo
```

También pueden configurarse mediante variables de entorno relativas a la raíz del proyecto:
- `OEM_MODEL_DIR` (por defecto `models/`)
- `OEM_SENSOR_CATALOG_PATH` (por defecto `data/raw/pmed_ubicacion.csv`)
- `OEM_WEATHER_CACHE_DIR` (por defecto `data/cache/open_meteo`)

> **Sin fallback silencioso:** si falta el artefacto real o falla la verificación SHA-256, la aplicación falla explícitamente con `ModelUnavailableError` y nunca cambia en silencio al modo demo.

### Tests y calidad de código

```bash
# Ejecutar toda la suite (unitarios, antifuga, contrato, TUI, E2E offline y auditoría H6)
pytest

# Verificar estilo y linting
ruff check .
```

---

## 4. Fuentes de datos y reglas clave

| Fuente | Uso |
| :--- | :--- |
| [Ayuntamiento de Madrid — Histórico puntos de medida](https://datos.madrid.es/dataset/208627-0-transporte-ptomedida-historico) | Lecturas de tráfico cada 15 min (`intensidad`, `ocupacion`, `carga`, `vmed`, `error`), filtrando `tipo_elem == 'M30'` y `error == 'N'`. |
| [Ayuntamiento de Madrid — Intensidad de tráfico](https://datos.madrid.es/dataset/202468-0-intensidad-trafico) | Catálogo de sensores M30 (ID, nombre y coordenadas). |
| [Ayuntamiento de Madrid — Meteorológicos horarios](https://datos.madrid.es/dataset/300352-0-meteorologicos-horarios) y [Estaciones](https://datos.madrid.es/dataset/300360-0-meteorologicos-estaciones) | Observaciones municipales desde 2019 (`temperature_c`, `precipitation_mm`, `wind_speed_kmh`), cruce por estación más cercana ($\le 15\text{ km}$) y tolerancia temporal $\le 30\text{ min}$. |
| [Open-Meteo Archive / Forecast](https://open-meteo.com/en/docs) | Complemento histórico (`rain_mm`, `visibility_m`, `weather_code` y huecos) y única fuente de previsión futura, siempre mediante caché JSON en disco (`FileWeatherCache`). |

- **Convención temporal de 15 minutos:** cada marca indica el **fin** del periodo (`floor(t_utc - 1s)`). La marca `08:00` pertenece a la hora `07:00`.
- **Intervalo de consulta:** semiabierto `[start_at, end_at)` con zona horaria obligatoria (`Europe/Madrid` / UTC), rechazando horas locales inexistentes (salto de primavera) y respetando `fold=0`/`fold=1` en el cambio de otoño.
- **Caché obligatoria:** escritura atómica por sensor, día UTC y tipo (`archive` sin caducidad; `forecast` con TTL por defecto de 15 minutos, sin devolver jamás previsiones caducadas).

---

## 5. Modelado, evaluación y rendimiento

- **Clasificación (`CongestionTrainer`):** 4 estados derivados de `road_load` (`<25` Fluido, `25–49` Moderado, `50–74` Denso, `>=75` Retención), balanceo por pesos inversos calculados exclusivamente en `train`, selección por Macro F1 en `validation`.
- **Regresión (`DelayTrainer`):** demora en `min/km` sobre un tramo de referencia de $1\text{ km}$ comparando `avg_speed_kmh` frente al percentil 90 de flujo libre del sensor ($v^{\text{ff}}_s$) calculado exclusivamente en `train`, selección por MAE en `validation`.
- **Cero *data leakage*:** división cronológica global ($T_0 < T_1 < T_2 < T_3$) antes de cualquier `fit`; `TrafficFeaturePipeline` aplica una *allowlist* estricta que excluye medidas contemporáneas de tráfico (`intensity_vph`, `occupancy_pct`, `road_load`, `avg_speed_kmh`) y lags.
- **Auditoría de rendimiento (Hito H6):** ver [docs/INFORME_RENDIMIENTO_H6.md](docs/INFORME_RENDIMIENTO_H6.md) (`p95 = 20.43 ms < 1.0 s`, `pico RSS = 276.4 MB < 4 GB`).

---

## 6. Supuestos y limitaciones del MVP

- El periodo histórico integrado comienza en **enero de 2019** (inicio del histórico meteorológico municipal).
- Solo se predicen **sensores M-30 conocidos** presentes simultáneamente en el catálogo y en el entrenamiento del artefacto cargado.
- La demora (`min/km`) es una estimación puntual derivada de `vmed` sobre 1 km respecto al P90 histórico del sensor; no simula vehículos, no controla semáforos ni calcula rutas completas.
- `precipitation_mm` municipal nunca se copia en `rain_mm`, ni se inventan `visibility_m` o `weather_code`.
- Las consultas futuras requieren previsión vigente de Open-Meteo dentro de su horizonte disponible; ante ausencia de cobertura o caché caducada sin red, el servicio informa con `WeatherUnavailableError` sin inventar datos.
- Los objetivos `Macro F1 > 0.75` y `MAE < 5.0 min/km` se verifican una sola vez en `test` y se reportan con transparencia (`cumple` / `no_cumple`) sin reajustar hiperparámetros contra `test`.
