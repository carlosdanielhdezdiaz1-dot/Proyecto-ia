# Segmentación de clientes con K-Means

Proyecto de Introducción a la Inteligencia Artificial (UPR). El objetivo es
agrupar clientes en segmentos accionables, describir cada segmento y proponer
una estrategia de marketing concreta.

El trabajo incluye dos casos:

* **Mall Customers**: 200 clientes descritos por edad, ingreso anual y score de
  gasto. Se generan cinco segmentos sintéticos con etiquetas conocidas para
  poder validar el agrupamiento con ARI.
* **RFM de un negocio local**: 400 clientes descritos por recencia, frecuencia
  y monetario, con cuatro perfiles de comportamiento.

Además de K-Means, se comparan Ward, Gaussian Mixture Models (GMM) y DBSCAN.
La idea no es quedarse con el algoritmo que “gane”, sino entender qué tan
estables y útiles son los grupos que produce cada uno.

## Inicio rápido

Requisitos: Python 3.10 o superior.

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt

python src/data_gen.py      # crea data/mall_synthetic.csv y data/rfm_local.csv
python src/experiment.py    # genera tablas, figuras y results/resumen.md
python -m pytest -q         # ejecuta las pruebas
```

En Windows, si `python` no está en el PATH, usa `py` en lugar de `python`:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

También puedes abrir la carpeta en VS Code. Con `Ctrl+Shift+B` se ejecuta el
experimento completo; en **Terminal → Ejecutar tarea…** están disponibles
`1) Generar datos`, `2) Experimento completo`, `3) Experimento rápido`,
`4) Pruebas` y `5) Revisar estilo (Ruff)`. En **Ejecutar y depurar** hay
configuraciones equivalentes.

## Resultados del experimento

Con la semilla `42`, los resultados principales son:

### Mall Customers

| Modelo | k | Silhouette | Davies-Bouldin | ARI vs. real | Estabilidad |
|---|---:|---:|---:|---:|---:|
| **K-Means** | 5 | **0.490** | 0.758 | 0.841 | 0.994 |
| Ward | 5 | 0.483 | 0.834 | 1.000 | 1.000 |
| GMM | 5 | 0.483 | 0.834 | 1.000 | 1.000 |
| DBSCAN | 5 | 0.569 | 0.662 | 0.760 | 1.000 |

DBSCAN obtiene la mejor Silhouette, pero deja **16 % de clientes como ruido**
(32 personas sin segmento). Ward y GMM recuperan perfectamente los cinco
segmentos sintéticos, aunque K-Means sigue siendo una opción muy estable y más
fácil de explicar. El `k=5` también es el mejor valor por Silhouette en este
conjunto, así que coincide el criterio estadístico con el requisito del
enunciado.

| Segmento | Clientes | Edad | Ingreso (k$) | Gasto | Mujeres |
|---|---:|---:|---:|---:|---:|
| Ahorradores de alto ingreso | 33 | 40.5 | 85.5 | 16.8 | 55 % |
| Jóvenes gastadores | 45 | 25.0 | 32.0 | 73.3 | 64 % |
| Conservadores | 36 | 45.6 | 25.8 | 18.7 | 58 % |
| Promedio | 50 | 48.0 | 55.5 | 47.9 | 60 % |
| VIP | 36 | 31.8 | 81.9 | 81.4 | 58 % |

### RFM del negocio local

| Modelo | k | Silhouette | Davies-Bouldin | ARI vs. real | Estabilidad |
|---|---:|---:|---:|---:|---:|
| **K-Means** | 4 | **0.393** | 0.942 | 0.418 | 0.994 |
| Ward | 4 | 0.349 | 0.971 | 0.479 | 1.000 |
| GMM | 4 | 0.364 | 0.985 | 0.435 | 0.909 |
| DBSCAN | 2 | 0.568 | 0.481 | 0.238 | 1.000 |

En RFM, el mejor `k` por Silhouette es 2, pero dos grupos no alcanzan para
distinguir fieles, ocasionales, clientes en riesgo y perdidos. Por eso se fija
`k=4`: es una decisión de negocio, no solo estadística. Ward logra el mejor ARI,
mientras que K-Means conserva una estabilidad muy alta entre semillas.

| Segmento | Clientes | Recencia (días) | Frecuencia | Monetario (CUP) |
|---|---:|---:|---:|---:|
| Perdidos | 87 | 196 | 1 | 321.7 |
| Ocasionales | 124 | 47 | 5 | 2 425.7 |
| Fieles | 68 | 6 | 14 | 11 131.6 |
| En riesgo | 121 | 82 | 2 | 1 135.6 |

La lectura de negocio es directa: los **fieles** son pocos pero concentran el
mayor gasto; los **perdidos** y **en riesgo** suman más de la mitad de la base y
son el objetivo natural de una campaña de reactivación.

Las cifras exactas, las tablas completas y las estrategias se guardan en
`results/resumen.md`. Los CSV y PNG quedan en `results/tables/` y
`results/figures/`.

### Cómo leer las métricas

| Métrica | Qué mide | Mejor valor |
|---|---|---|
| **Silhouette** | Separación y cohesión de los clusters. | Más alto |
| **Davies-Bouldin** | Similitud entre cada cluster y el más parecido. | Más bajo |
| **Calinski-Harabasz** | Relación entre dispersión interna y externa. | Más alto |
| **ARI** | Coincidencia con las etiquetas reales. Solo existe en datos sintéticos. | 1.0 |
| **Estabilidad ARI** | Acuerdo medio entre ejecuciones con distintas semillas. | 1.0 |

Silhouette alta no siempre significa “mejor segmentación de negocio”: un
`k=2` suele separar muy bien dos grupos grandes, pero puede ser demasiado
grueso para diseñar campañas. Por eso el proyecto fija `k=5` en el mall (el
enunciado pide cinco segmentos) y `k=4` en RFM, y usa las métricas para
comparar la calidad de esos grupos.

## Opciones de la línea de comandos

```bash
python src/experiment.py --help
```

| Opción | Valor por defecto | Uso |
|---|---|---|
| `--datasets` | `both` | `both`, `mall` o `rfm`. |
| `--mall-csv` | — | Ruta al CSV real de Kaggle. |
| `--seed` | `42` | Semilla de generación y de los modelos. |
| `--k-mall` | `5` | Segmentos del mall. |
| `--k-rfm` | `4` | Segmentos RFM. |
| `--repeats` | `20` | Repeticiones para medir estabilidad. |
| `--output-dir` | `results/` | Carpeta alternativa de salida. |
| `--no-figures` | — | Genera solo tablas. |
| `--no-generar` | — | Falla si faltan los CSV en vez de crearlos. |
| `--quiet` | — | Muestra solo errores. |

Ejemplos:

```bash
# Solo el caso RFM, con 3 segmentos y salida en una carpeta temporal
python src/experiment.py --datasets rfm --k-rfm 3 --output-dir resultados_prueba

# Dataset real de Kaggle
python src/experiment.py --datasets mall --mall-csv data/Mall_Customers.csv

# Versión rápida para revisar que todo funciona
python src/experiment.py --datasets both --repeats 5 --no-figures
```

## Salidas

| Archivo | Contenido |
|---|---|
| `results/tables/mall_eda.csv` | Estadísticas descriptivas del mall. |
| `results/tables/mall_seleccion_k.csv` | WCSS, Silhouette y Davies-Bouldin para cada `k`. |
| `results/tables/mall_comparacion.csv` | Comparación K-Means, Ward, GMM y DBSCAN. |
| `results/tables/mall_perfiles_kmeans.csv` | Perfil medio, nombre y estrategia de cada segmento. |
| `results/tables/mall_asignaciones.csv` | Cliente, cluster y segmento asignado. |
| `results/tables/rfm_*.csv` | Equivalentes para el caso RFM (incluye `rfm_asignaciones.csv`). |
| `results/figures/mall_seleccion_k.png` | Codo, Silhouette y Davies-Bouldin. |
| `results/figures/mall_proyeccion_pca.png` | Proyección PCA por algoritmo. |
| `results/figures/mall_comparacion.png` | Barras comparativas. |
| `results/figures/mall_kmeans_2d_3d.png` | Vista 2D y 3D de los segmentos. |
| `results/figures/rfm_kmeans.png` | Tres vistas 2D de los segmentos RFM. |
| `results/resumen.md` | Informe breve con métricas, perfiles y estrategias. |

## Metodología

1. **Generación o carga de datos.** Los datos sintéticos usan una semilla fija,
   de modo que cualquier persona obtiene las mismas filas. Los perfiles del
   mall se construyen con medias y desviaciones realistas; los RFM usan una
   Poisson para la frecuencia y una gamma para el ticket.
2. **Preprocesado.** Se validan las columnas, se aplica `log1p` a las variables
   RFM (muy asimétricas) y se estandariza todo con `StandardScaler`. Sin
   estandarizar, el ingreso dominaría por su escala.
3. **Selección de `k`.** Se prueban valores de 2 a 10 y se miran el codo,
   Silhouette y Davies-Bouldin. La decisión final combina esas señales con el
   requisito de negocio.
4. **Comparación.** K-Means, Ward y GMM usan el mismo `k`. DBSCAN busca `eps` y
   `min_samples` y descarta soluciones con más de 25 % de ruido o menos de dos
   clusters.
5. **Estabilidad.** Para K-Means y GMM se repiten los ajustes con semillas
   distintas y se calcula el ARI medio entre todos los pares de particiones.
   Ward y DBSCAN son deterministas, por eso su estabilidad es 1.0.
6. **Perfiles.** Los clusters se resumen con medias (mall) o medianas (RFM),
   porque las medianas resisten mejor los valores extremos de gasto. Los
   nombres se asignan con reglas explicables, no con un modelo aparte.
7. **Estrategias.** Cada segmento tiene una acción de marketing concreta. La
   tabla final está pensada para que alguien de negocio pueda usarla sin leer
   el código.

## Uso del dataset real de Kaggle

Descarga **Mall Customer Segmentation Data** desde Kaggle y guárdalo como
`data/Mall_Customers.csv`. El cargador acepta tanto los nombres originales
(`Genre`, `Annual Income`, `Spending Score`) como los que usa este proyecto
(`Gender`, `Annual Income (k$)`, `Spending Score (1-100)`).

```bash
python src/experiment.py --datasets mall --mall-csv data/Mall_Customers.csv
```

El dataset real no trae `true_segment`, así que el ARI se muestra como no
disponible. Todo lo demás —selección de `k`, comparación, perfiles, figuras y
asignaciones— funciona igual. No se inventan etiquetas reales para “aprobar”
la validación.

## Pruebas

```bash
python -m pytest -q
```

Las pruebas cubren:

* rangos y reproducibilidad de los datos;
* normalización del CSV de Kaggle;
* estandarización y transformación logarítmica;
* métricas internas y estabilidad;
* comparación de algoritmos;
* nombres y estrategias de los perfiles;
* pipeline completo, tablas, figuras y resumen.

Si quieres comprobar el estilo con Ruff:

```bash
pip install ruff
ruff check src tests
ruff format --check src tests
```

## Estructura

```text
segmentacion-clientes-pulido/
├── data/                     # CSV de entrada
├── results/                  # tablas, figuras y resumen generados
├── src/
│   ├── segmentacion/
│   │   ├── config.py         # rutas, semilla y umbrales
│   │   ├── data.py           # generación y carga de datos
│   │   ├── preprocessing.py  # log1p + estandarización
│   │   ├── metrics.py        # Silhouette, DB, CH, ARI, estabilidad
│   │   ├── clustering.py     # selección de k y comparación
│   │   ├── profiles.py       # perfiles y marketing
│   │   ├── plots.py          # figuras
│   │   └── pipeline.py       # orquestación y CLI
│   ├── data_gen.py           # entrada para generar datos
│   └── experiment.py         # entrada para el experimento
├── tests/
├── requirements.txt
└── pyproject.toml
```

## Decisiones y limitaciones

* Los datos son sintéticos. Sirven para practicar el flujo completo y comparar
  algoritmos, pero no sustituyen un análisis con clientes reales.
* El ARI solo es válido porque los segmentos del mall fueron generados con
  etiquetas conocidas. En un caso real no habría una “verdad” que comparar.
* K-Means asume clusters aproximadamente esféricos y de tamaño parecido. Por
  eso se comparan Ward y GMM; DBSCAN ayuda a detectar grupos con forma
  arbitraria y outliers, pero puede dejar clientes sin asignar.
* Los nombres de los segmentos son una ayuda para comunicar, no una verdad
  absoluta. Conviene revisarlos con el equipo de negocio antes de lanzar una
  campaña.
* Las estrategias son ejemplos razonables; no se midió su impacto real.

## Solución de problemas

| Problema | Solución |
|---|---|
| `python` abre la Microsoft Store | Usa `py` o instala Python desde python.org y marca “Add to PATH”. |
| `Activate.ps1` no se puede ejecutar | Ejecuta `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` una vez. |
| Faltan `data/*.csv` | Ejecuta `python src/data_gen.py` o deja que el pipeline los genere. |
| No aparecen las figuras | Revisa que no hayas usado `--no-figures`; se guardan en `results/figures/`. |
| VS Code no encuentra el intérprete | Selecciona `.venv\Scripts\python.exe` con `Ctrl+Shift+P → Python: Select Interpreter`. |

## Nota académica

El proyecto prioriza que el proceso sea reproducible, que las decisiones estén
justificadas y que los resultados se puedan explicar. Si se entrega como
trabajo de curso, revisa las normas de tu institución sobre el uso de
herramientas de asistencia y cita las fuentes que correspondan.
