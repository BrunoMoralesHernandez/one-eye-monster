# Spec 002 — Datos de Madrid y meteorología

**Estado:** Validado e implementado  
**Referencias:** [PLAN.md](../PLAN.md), [CONSTITUTION.md](../CONSTITUTION.md), [Spec 001](001-arquitectura-y-contratos.md)

## Guía rápida (en 1 minuto)

Este documento explica cómo pasamos de los ficheros brutos a una **tabla limpia por sensor y hora**:

- **Los datos originales no se tocan:** se guardan tal cual en `data/` y se registra la **huella SHA-256** de cada archivo (un código de 64 caracteres que cambia si el contenido cambia; sirve para detectar modificaciones). El resultado limpio se escribe aparte en Parquet particionado por año y mes.
- **Filtro temprano de tráfico:** leemos los CSV mensuales por bloques (*chunks*) para no saturar la RAM. Solo nos quedamos con sensores `M30` y filas sin fallo (`error == 'N'`). Cualquier número negativo se convierte en `NaN`.
- **De 15 minutos a 1 hora:** cada hora se resume calculando la **media** de sus cuartos de hora válidos (nunca la suma, porque `intensidad` ya viene en vehículos/hora) y anotando cuántos cuartos válidos hubo (`valid_15min_observations`). La marca de cada cuarto de hora indica el **fin** del periodo: la marca de las 08:00 cubre de 07:45 a 08:00 y se asigna a la hora de las 07:00.
- **Clima híbrido (desde 2019):** para entrenar usamos primero las estaciones meteorológicas del Ayuntamiento de Madrid más cercanas al sensor, y rellenamos con **Open-Meteo Archive** (datos históricos ya cerrados) lo que el Ayuntamiento no mide (`rain`, `visibility`, `weather_code`) o los huecos puntuales. Para predecir el futuro usamos siempre **Open-Meteo Forecast** (previsiones que la API calcula para horas futuras).
- **Caché obligatoria:** toda petición a Open-Meteo pasa por disco, con **un fichero por sensor y día**. El histórico guardado no caduca; las previsiones caducan a los 15 minutos y nunca se reutilizan en silencio si están obsoletas (*stale*, es decir, fuera de plazo).

---

## 1. Objetivo y alcance

Definir la ingesta, limpieza, agregación horaria, cruce geográfico/temporal con meteorología y caché local para construir el dataset horario integrado de la M30 sin superar el presupuesto de memoria local.

Componentes incluidos:
- `MadridTrafficLoader`, `MadridSchemaNormalizer` (`data/madrid_traffic.py`)
- `MadridSensorCatalogLoader` (`data/sensor_catalog.py`)
- `HourlyTrafficAggregator` (`data/aggregation.py`)
- `MadridWeatherLoader`, `MadridWeatherStationCatalog`, `NearestWeatherStationResolver` (`data/madrid_weather.py`)
- `WeatherCache`, `FileWeatherCache` (`data/weather_cache.py`)
- `OpenMeteoClient` (`data/open_meteo.py`)
- `MadridDatasetBuilder` (`data/dataset_builder.py`)

## 2. Fuera de alcance

- Cálculo de etiquetas (`TrafficState`, demora P90), división `train/validation/test` y features de calendario (ver [Spec 003](003-etiquetas-y-features.md)).
- Integración de años anteriores a **enero de 2019** (fecha de inicio del histórico meteorológico municipal).
- Imputar o inventar valores de tráfico (`road_load`, `avg_speed_kmh`) o deducir `visibility` / `weather_code` a partir de datos municipales no equivalentes.

## 3. Fuentes oficiales y esquemas de datos

### 3.1 Fuentes de datos

| Fuente | Uso | Enlace oficial |
|---|---|---|
| Histórico de tráfico (15 min) | Medidas de `intensidad`, `ocupacion`, `carga`, `vmed`, `error` | [datos.madrid.es — Histórico puntos de medida](https://datos.madrid.es/dataset/208627-0-transporte-ptomedida-historico) |
| Catálogo de puntos de medida | Nombre y coordenadas de sensores M30 | [datos.madrid.es — Intensidad de tráfico](https://datos.madrid.es/dataset/202468-0-intensidad-trafico) |
| Meteorología municipal horaria | Observaciones locales desde 2019 | [datos.madrid.es — Meteorológicos horarios](https://datos.madrid.es/dataset/300352-0-meteorologicos-horarios) |
| Estaciones meteorológicas | Ubicación de estaciones municipales | [datos.madrid.es — Estaciones meteorológicas](https://datos.madrid.es/dataset/300360-0-meteorologicos-estaciones) |
| Open-Meteo Archive / Forecast | Complemento histórico y previsión futura | [open-meteo.com/en/docs](https://open-meteo.com/en/docs) |

Cada archivo descargado se registra en un manifiesto local, `data/manifest.csv`, con una fila por archivo: URL exacta, fecha de descarga y huella SHA-256.

### 3.2 Tablas de salida (`DataFrame`)

Los nombres de columna, tipos y unidades siguen las tablas de `PLAN.md` (secciones 4.1 a 4.3):

1. **Tráfico normalizado (15 min):** `sensor_id` (`int32`), `observed_at` (`datetime64[ns, Europe/Madrid]`), `intensity_vph`, `occupancy_pct`, `road_load`, `avg_speed_kmh` (`float32`), `quality_status` (`category`, solo `'N'`) e `integration_samples` (`Int16`).
2. **Catálogo de sensores:** `sensor_id` (`int32`), `central_code` (`string`), `sensor_name` (`string`), `utm_x`, `utm_y`, `latitude`, `longitude` (`float64`).
3. **Dataset horario integrado** (clave única `sensor_id` + `hour_utc`):
   - **Tráfico:** `local_datetime`, medias horarias de las 4 variables y `valid_15min_observations` (`Int8`, de 1 a 4).
   - **Clima:** `temperature_c`, `precipitation_mm`, `rain_mm`, `visibility_m`, `wind_speed_kmh` (`float32`) y `weather_code` (`Int16`).
   - **Trazabilidad:** `source_location_id`, `weather_match_distance_minutes` (`Int16`), `station_distance_km` (`float32`) y `municipal_fields_count` (`Int8`, de 0 a 3: número de variables de temperatura, precipitación y viento que vienen de estaciones municipales en esa hora).

## 4. Reglas de procesamiento y casos de error

### 4.1 Limpieza y agregación del tráfico

1. **Lectura por bloques:** se procesa archivo a archivo y por *chunks* sin cargar años enteros en memoria. Se conserva el borde entre bloques para no partir una hora a la mitad.
2. **Variantes de columnas:** `MadridSchemaNormalizer` unifica `id`/`idelem` → `sensor_id`. Si un fichero no permite identificar sensores `M30` o carece de columna obligatoria, se rechaza con error explícito.
3. **Filtro de calidad:** se descartan de inmediato filas no `M30` o con `error != 'N'`. En las 4 medidas numéricas, cualquier valor `< 0` pasa a `NaN` (el valor `0` sí se conserva en esta fase).
4. **Duplicados `(sensor_id, instante_utc)`:** si son copias idénticas, se deja una; si tienen valores distintos en conflicto, se descartan ambas y se anota en el informe de calidad.
5. **Conversión a UTC y agregación:**
   - **Convención temporal:** la marca de cada cuarto de hora indica el **fin** del periodo. Cada marca `t` pertenece a la hora que empieza en `floor(t − 1 s)`: la marca 08:00 pertenece a la hora 07:00 y la marca 08:15 a la hora 08:00.
   - **Horas ambiguas (cambio de otoño):** la marca temporal no incluye `fold`, así que se asigna según el orden de aparición en el fichero. La primera aparición de la hora ambigua recibe `fold=0`; la segunda, que aparece tras el retroceso de 03:00 a 02:00, recibe `fold=1`. Si el orden no es coherente (por ejemplo, no hay retroceso o aparecen más de dos ocurrencias), esa franja se pone en cuarentena y se anota en el informe de calidad. Los huecos de datos no afectan a la regla, que se basa en la secuencia de marcas existentes.
   - Las horas locales inexistentes (salto de primavera) no deberían aparecer en los datos; si aparecen, se ponen en cuarentena.
   - La fecha local se convierte a UTC antes de agrupar por hora.
   - Para cada `(sensor_id, hour_utc)` se calcula la **media aritmética** de los valores válidos de cada magnitud y se cuenta `valid_15min_observations`.
   - Solo son elegibles las horas con `valid_15min_observations >= min_valid_15min_observations` (**fijado en `2`** tras analizar la distribución real de cuartos de hora en 2024: `1: 16,122`, `2: 20,723`, `3: 34,290`, `4: 2,293,885` según `data/processed/h2_quality_report.json`).

### 4.2 Cruce meteorológico híbrido

1. **Asignación geográfica:** cada sensor M30 se asocia a su estación municipal más cercana con coordenadas válidas (`NearestWeatherStationResolver`), guardando la distancia en `station_distance_km`. **Distancia máxima:** 15 km (`max_station_distance_km`). Si la estación más cercana está más lejos, el sensor no se cruza con estaciones municipales y sus horas usan solo Open-Meteo (`municipal_fields_count = 0`).
2. **Prioridad de fuentes en histórico:**
   - Se usan primero las variables medidas por la estación municipal (`temperature_c`, `precipitation_mm`, `wind_speed_kmh`).
   - Open-Meteo Archive rellena las variables que el Ayuntamiento no ofrece (`rain_mm`, `visibility_m`, `weather_code`) y los huecos puntuales.
   - **Prohibido mezclar conceptos:** la precipitación municipal nunca se copia en `rain_mm`, ni se inventan `visibility_m` o `weather_code`.
   - `municipal_fields_count` indica cuántas de las tres variables municipales vienen de la estación en esa hora. El detalle de qué campo se rellenó con Open-Meteo queda registrado en el informe de calidad.
3. **Tolerancia temporal:** el cruce por `hour_utc` exige una diferencia máxima de **30 minutos** (`weather_match_distance_minutes <= 30`). En caso de empate, se prefiere el instante anterior. La convención temporal de las observaciones municipales horarias debe confirmarse antes de fijar esta tolerancia.
4. **Cobertura mínima (Hito H2):** al menos el **95 %** de las horas de tráfico elegibles deben quedar con su contexto meteorológico completo. Si es menor, H2 se detiene hasta revisar y aprobar una excepción documentada. La excepción registra: porcentaje alcanzado, causa, sensores y horas afectados, impacto en el dataset y aprobación explícita del usuario.

> **Decisión adoptada y validada (cruce híbrido municipal + Open-Meteo Historical Forecast):** Se mantiene el cruce híbrido descrito arriba combinando observaciones de las estaciones municipales de Madrid (`temperature_c`, `precipitation_mm`, `wind_speed_kmh`; `max_match_distance_minutes = 0 <= 30`, distancia media `1.72 km`, 4 sensores sin estación cercana: `6707, 6711, 6738, 6785`) con el endpoint **Open-Meteo Historical Forecast** (`historical-forecast-api.open-meteo.com/v1/forecast`, elegido porque `archive-api` / ERA5 devuelve `visibility` nula en 2024) para aportar `rain_mm`, `visibility_m`, `weather_code` y cubrir huecos puntuales municipales (`open_meteo_fallback_counts`: `193,720` en temperatura, `1,269,564` en precipitación, `1,419,028` en viento). Con esta configuración se alcanzó una cobertura completa del **`99.99 %`** (`2,348,625 / 2,348,898` horas elegibles, `open_meteo_failed_sensors = []`).

### 4.3 Caché de Open-Meteo (`FileWeatherCache`)

- **Clave única (SHA-256):** combina tipo (`archive` o `forecast`), coordenadas del sensor, día UTC, lista de variables, unidades y versión de esquema.
- **Estructura:** un fichero JSON por sensor, día y tipo. Dentro se guardan las 24 horas del día con las variables pedidas.
- **Consulta parcial:** si el fichero del día ya existe, solo se piden a Open-Meteo las horas que faltan. Así, dos consultas de franjas solapadas (por ejemplo, 09:00–11:00 y 10:00–12:00) comparten las horas ya descargadas.
- **Primera consulta:** si el fichero del sensor y día no existe, se pide a Open-Meteo y se guarda.
- **Escritura atómica:** se escribe en un fichero temporal y se renombra para evitar JSON corruptos a mitad de escritura.
- **Caducidad:**
  - `archive` (histórico cerrado): no caduca mientras coincidan clave y checksum.
  - `forecast` (previsión futura): cada bloque de horas guarda su fecha de descarga y caduca según `forecast_ttl_minutes` (por defecto 15 min). Cuando caduca, se vuelve a pedir el bloque completo de horas necesarias y se reescribe; no se renueva el día entero. Si la renovación falla por red, se lanza error de clima no disponible; **nunca se devuelve una previsión caducada como si fuera actual**.

### 4.4 Resumen de errores y cuarentena

| Problema detectado | Qué hace el sistema |
|---|---|
| Hash SHA-256 distinto al del manifiesto o columna obligatoria ausente | Aborta la lectura de ese archivo. |
| Registro no `M30` o `error != 'N'` | Se descarta antes de acumular en memoria. |
| Medida de tráfico negativa (`< 0`) | Se convierte a `NaN` en esa columna. |
| Duplicado con valores contradictorios | Se excluye esa clave horaria y se registra en el informe de calidad. |
| Hora ambigua sin orden coherente de marcas, u hora inexistente | Se pone en cuarentena esa franja y se registra en el informe de calidad. |
| Sensor con estación a más de 15 km | Sus horas usan solo Open-Meteo y se registra en el informe. |
| Cobertura meteorológica `< 95 %` sobre horas elegibles | Bloquea el cierre del hito H2. |
| Caché corrupta o forecast caducado sin red disponible | Invalida la entrada y falla con error explícito (`WeatherUnavailableError` en consulta). |

## 5. Dependencias

- Stack aprobado: Python 3.10+, `pandas`, `numpy`, biblioteca estándar (`hashlib`, `json`, `zoneinfo`, `pathlib`, `urllib`).
- **`pyarrow` (autorizada e instalada en `pyproject.toml`, v26.0.1):** motor utilizado por `pandas` para leer y escribir el dataset Parquet particionado de la sección 3.2.
- **`pyproj` (no necesaria):** no fue requerida al coincidir los sistemas de coordenadas utilizados en los catálogos municipales.

## 6. Ejemplo práctico: de 15 minutos a 1 hora

Cuatro lecturas de un sensor M30 el `2024-01-15` (`Europe/Madrid`, UTC+1), todas con `error == 'N'`. La marca indica el fin del periodo:

| Marca local | Periodo que cubre | `intensity_vph` | `occupancy_pct` | `road_load` | `avg_speed_kmh` | Hora asignada (local) |
|---|---|---:|---:|---:|---:|---|
| 08:00 | 07:45–08:00 | 400 | 10 | 20 | 50 | 07:00 |
| 08:15 | 08:00–08:15 | 800 | 20 | 40 | 40 | 08:00 |
| 08:30 | 08:15–08:30 | 1200 | 30 | 60 | 30 | 08:00 |
| 08:45 | 08:30–08:45 | 600 | 15 | 30 | -1 *(ausente)* | 08:00 |

Resultados agregados:
- **Hora 07:00 local (`2024-01-15 06:00Z`):** un solo cuarto de hora válido, así que `valid_15min_observations = 1`. Con un umbral de 2 cuartos, esta hora no sería elegible.
- **Hora 08:00 local (`2024-01-15 07:00Z`):**
  - `intensity_vph` = `(800 + 1200 + 600) / 3` = **866.67** (media, no suma).
  - `occupancy_pct` = `(20 + 30 + 15) / 3` = **21.67**.
  - `road_load` = `(40 + 60 + 30) / 3` = **43.33**.
  - `avg_speed_kmh` = `(40 + 30) / 2` = **35.0** (el `-1` se convierte en `NaN` y no entra en la media).
  - `valid_15min_observations` = **3**.

## 7. Tests obligatorios

1. **Filtrado y negativos:** descarta filas con `tipo_elem != 'M30'` o `error != 'N'`, convierte negativos a `NaN` y mantiene los ceros.
2. **Variantes y lectura por chunks:** unifica `id`/`idelem` y produce exactamente el mismo agregado horario leyendo un archivo de golpe o partido en chunks que cortan una hora por la mitad.
3. **Duplicados:** elimina duplicados exactos sin inflar `valid_15min_observations` y envía a cuarentena los duplicados con valores contradictorios.
4. **Agregación por medias y convención temporal:** verifica con el ejemplo de la sección 6 que la marca 08:00 pertenece a la hora de las 07:00, que `intensity_vph` se promedia y que un `NaN` en `avg_speed_kmh` solo reduce el denominador de esa columna.
5. **Zonas horarias y DST:** convierte `Europe/Madrid` a `hour_utc` asignando `fold=0` y `fold=1` a las dos ocurrencias de la hora ambigua de otoño según el orden de las marcas, mantiene separadas las dos horas UTC resultantes, pone en cuarentena las secuencias sin retroceso coherente y tolera huecos de datos en esa franja.
6. **Cruce meteorológico y separación de variables:** asigna la estación más cercana, respeta la tolerancia de $\le 30$ minutos, aplica el límite de 15 km, no copia precipitación municipal en `rain_mm`, deja `visibility_m`/`weather_code` en `NaN` si Open-Meteo no los aporta y calcula `municipal_fields_count` correctamente.
7. **Cálculo de cobertura ($\ge 95\\%$):** calcula el porcentaje sobre las horas de tráfico elegibles sin eliminar del denominador las horas en las que falle el clima.
8. **Caché Open-Meteo:** comprueba con reloj y red simulados que un *hit* vigente no hace peticiones HTTP, que dos franjas solapadas reutilizan las horas ya guardadas y solo piden las que faltan, que `archive` y `forecast` tienen claves/caducidad distintas, que una escritura a medias no corrompe el archivo anterior y que un bloque de `forecast` caducado no se devuelve como vigente.

## 8. Criterios de aceptación

- [x] **CA-002-1:** Existe un manifiesto (`data/manifest.csv`) con URL, fecha y SHA-256 de los archivos crudos utilizados, y los originales en `data/` permanecen intactos. *(Verificado: `data/manifest.csv` registra los 39 ficheros crudos descargados y `build_dataset.py` verifica todos los SHA-256 antes de procesar.)*
- [x] **CA-002-2:** La ingesta procesa los datos por meses/chunks y genera el dataset horario en Parquet particionado cumpliendo los esquemas y tipos de la sección 3.2. *(Verificado: `13` ficheros Parquet generados en `data/processed/integrated_hourly` con `2,348,898` filas y `306` sensores únicos.)*
- [x] **CA-002-3:** Queda documentada, con evidencia de los datos reales, la convención de marca temporal de 15 minutos (fin del periodo) y el valor elegido para `min_valid_15min_observations`. *(Verificado: `min_valid_15min_observations = 2` respaldado por la distribución real `1: 16,122`, `2: 20,723`, `3: 34,290`, `4: 2,293,885` en `data/processed/h2_quality_report.json`.)*
- [x] **CA-002-4:** El informe de calidad del hito H2 acredita una cobertura meteorológica $\ge 95\\%$ sobre registros elegibles (o cuenta con una excepción documentada y aprobada por el usuario). *(Verificado: `99.99 %` / `0.999884` en `data/processed/h2_quality_report.json`, `2,348,625 / 2,348,898` horas completas, `meets_coverage_threshold: true`.)*
- [x] **CA-002-5:** Todos los tests de la sección 7 pasan en local sin realizar llamadas reales a Internet. *(Verificado en `tests/data/`.)*
