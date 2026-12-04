# Informe de Auditoría de Rendimiento — Hito H6

**Proyecto:** O.N.E. E.Y.E. M.O.N.S.T.E.R.  
**Referencia:** [Spec 005 §7 — Protocolo de rendimiento](specs/005-servicio-tui-e-integracion.md)  
**Test reproducible:** `tests/test_e2e_and_performance.py::test_h6_performance_audit_30_repetitions_24h_cached`

---

## 1. Entorno de ejecución

| Parámetro | Valor medido |
| :--- | :--- |
| **Sistema operativo** | Linux `6.12.95+deb12-amd64` (`x86_64`) |
| **CPU** | 16 hilos lógicos |
| **RAM total del equipo** | 15 GiB |
| **Python** | `3.11.2` |
| **Librerías principales** | `pandas=3.1.2`, `numpy=2.4.6`, `scikit-learn=1.9.1`, `xgboost=3.2.0`, `pyarrow=26.0.1`, `textual=8.2.8`, `rich=15.0.0` |

---

## 2. Protocolo ejecutado

Siguiendo exactamente el protocolo del Hito H6 (Spec 005 §7):

1. El artefacto `ModelArtifact` y el catálogo M30 se cargan **una sola vez** en memoria mediante `main.create_app(...)`.
2. Se pre-cargan las 24 horas futuras de previsión meteorológica vigentes en `FileWeatherCache`.
3. Se bloquea explícitamente la red mediante stub (`http_get` lanza `AssertionError` ante cualquier intento HTTP).
4. Se ejecutan **30 repeticiones consecutivas** de `service.predict(request)` para **1 sensor y 24 horas consecutivas** sin cachear `ForecastResult`.
5. Se miden la latencia por consulta con `time.perf_counter()` y el pico de memoria residente (RSS) del proceso con `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`.

---

## 3. Resultados obtenidos

| Métrica | Valor medido | Objetivo H6 | Estado |
| :--- | ---: | ---: | :---: |
| **Latencia p50 (mediana)** | `16.54 ms` (`0.0165 s`) | — | — |
| **Latencia media** | `16.86 ms` (`0.0169 s`) | — | — |
| **Latencia p95** | **`20.43 ms` (`0.0204 s`)** | `< 1.0 s` | **CUMPLE** |
| **Latencia máxima** | `23.44 ms` (`0.0234 s`) | — | — |
| **Pico de memoria RSS** | **`276.4 MB` (`0.27 GB`)** | `< 4000 MB` (`< 4 GB`) | **CUMPLE** |

*(Nota: la medición se ejecutó sobre un artefacto sintético E2E de referencia para validar el pipeline completo de inferencia offline sin red; al entrenar el artefacto definitivo con el histórico completo de Madrid deberá repetirse este mismo test/auditoría para dejar constancia del tamaño real del modelo final.)*
