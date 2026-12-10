# Informe de Auditoría de Rendimiento — Hito H6

**Proyecto:** O.N.E. E.Y.E. M.O.N.S.T.E.R.  
**Referencia:** [Spec 005 §7 — Protocolo de rendimiento](specs/005-servicio-tui-e-integracion.md)  
**Artefacto auditado:** `models/m30-2024-v1/` (`model_version: "m30-2024-v1"`)  
**Registro JSON real:** `data/processed/h6_real_audit.json`  
**Test automatizado reproducible:** `tests/test_e2e_and_performance.py::test_h6_performance_audit_30_repetitions_24h_cached`

---

## 1. Entorno de ejecución

| Parámetro | Valor medido |
| :--- | :--- |
| **Sistema operativo** | `Linux 5.15.153.1-microsoft-standard-WSL2 (x86_64)` |
| **CPU** | `16` hilos lógicos |
| **RAM total del equipo** | `7.54 GiB` |
| **Python** | `3.12.3` |
| **Librerías principales** | `pandas=3.1.2`, `numpy=2.5.5`, `scikit-learn=1.10.0`, `xgboost=3.4.1`, `pyarrow=26.0.1`, `textual=8.2.8`, `rich=15.0.0` |

---

## 2. Protocolo ejecutado

Siguiendo exactamente el protocolo del Hito H6 (Spec 005 §7) sobre el artefacto real entrenado `models/m30-2024-v1/`:

1. El artefacto `ModelArtifact` (`models/m30-2024-v1/`) y el catálogo M30 (`data/raw/pmed_ubicacion.csv`) se cargan **una sola vez** en memoria mediante `main.create_app(...)`.
2. Se pre-cargan las 24 horas futuras de previsión meteorológica vigentes en `FileWeatherCache` para el sensor **`3488`** en la ventana local **`2026-12-10 16:00` – `2026-12-11 16:00`** (`Europe/Madrid`).
3. Se bloquea explícitamente la red mediante stub (`http_get` lanza error ante cualquier intento HTTP).
4. Se ejecutan **30 repeticiones consecutivas** de `service.predict(request)` para el sensor **`3488`** y **24 horas consecutivas** sin cachear `ForecastResult`.
5. Se miden la latencia por consulta con `time.perf_counter()` y el pico de memoria residente (RSS) del proceso con `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`.

---

## 3. Resultados obtenidos (`models/m30-2024-v1/`)

| Métrica | Valor medido | Objetivo H6 | Estado |
| :--- | ---: | ---: | :---: |
| **Latencia p50 (mediana)** | `20.67 ms` (`0.0207 s`) | — | — |
| **Latencia media** | `22.04 ms` (`0.0220 s`) | — | — |
| **Latencia p95** | **`31.76 ms` (`0.0318 s`)** | `< 1000 ms` (`< 1.0 s`) | **CUMPLE** |
| **Latencia máxima** | `34.14 ms` (`0.0341 s`) | — | — |
| **Pico de memoria RSS** | **`239.78 MB` (`0.23 GiB`)** | `< 4000 MB` (`< 4 GB`) | **CUMPLE** |

---

## 4. Tamaño en disco del artefacto (`models/m30-2024-v1/`)

| Archivo | Tamaño exacto (bytes) | Tamaño legible |
| :--- | ---: | ---: |
| `classifier.joblib` | `2,208,392` | `2.11 MiB` |
| `regressor.joblib` | `580,638` | `567.03 KiB` |
| `metadata.json` | `16,357` | `15.97 KiB` |
| `feature_pipeline.joblib` | `11,816` | `11.54 KiB` |
| `evaluation.json` | `10,710` | `10.46 KiB` |
| **Total del artefacto** | **`2,827,913`** | **`2.70 MiB`** |
