# Resumen del experimento de segmentación

Generado: 2026-12-03 19:20

El ARI solo se calcula cuando el dataset incluye la columna `true_segment`; en datos reales se muestra como no disponible.

## Mall Customers

- Clientes analizados: **200**
- Segmentos usados (k): **5**
- Mejor k por Silhouette: **5**
- Silhouette de K-Means: **0.490**
- ARI frente a los segmentos reales: **0.841**
- Semilla: `42` · repeticiones de estabilidad: `20`

### Comparación de algoritmos

| algoritmo | k | silhouette | davies_bouldin | ARI_vs_real | estabilidad_ARI | ruido_% |
| --- | --- | --- | --- | --- | --- | --- |
| K-Means | 5 | 0.49 | 0.758 | 0.841 | 0.994 | 0 |
| Jerárquico (Ward) | 5 | 0.483 | 0.834 | 1 | 1 | 0 |
| GMM | 5 | 0.483 | 0.834 | 1 | 1 | 0 |
| DBSCAN | 5 | 0.569 | 0.662 | 0.76 | 1 | 16 |

### Perfiles encontrados

| cluster | clientes | Edad | Ingreso anual (k$) | Score de gasto | % mujeres | segmento |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 33 | 40.5 | 85.5 | 16.8 | 55 | Ahorradores de alto ingreso |
| 1 | 45 | 25 | 32 | 73.3 | 64 | Jóvenes gastadores |
| 2 | 36 | 45.6 | 25.8 | 18.7 | 58 | Conservadores |
| 3 | 50 | 48 | 55.5 | 47.9 | 60 | Promedio |
| 4 | 36 | 31.8 | 81.9 | 81.4 | 58 | VIP |

### Estrategias sugeridas

- **Ahorradores de alto ingreso**: Mensajes de calidad y garantía, servicio postventa y reactivación con ofertas exclusivas de alto valor.
- **Jóvenes gastadores**: Promociones de tendencia, contenido en redes sociales, ofertas flash y cupones por referidos.
- **Conservadores**: Descuentos por volumen, combos básicos y comunicación clara de precio.
- **Promedio**: Ofertas generales, ventas cruzadas e incentivos para subir de nivel de compra.
- **VIP**: Programa de fidelización premium, acceso anticipado a novedades y atención personalizada.

## RFM negocio local

- Clientes analizados: **400**
- Segmentos usados (k): **4**
- Mejor k por Silhouette: **2**
- Silhouette de K-Means: **0.393**
- ARI frente a los segmentos reales: **0.418**
- Semilla: `42` · repeticiones de estabilidad: `20`

### Comparación de algoritmos

| algoritmo | k | silhouette | davies_bouldin | ARI_vs_real | estabilidad_ARI | ruido_% |
| --- | --- | --- | --- | --- | --- | --- |
| K-Means | 4 | 0.393 | 0.942 | 0.418 | 0.994 | 0 |
| Jerárquico (Ward) | 4 | 0.349 | 0.971 | 0.479 | 1 | 0 |
| GMM | 4 | 0.364 | 0.985 | 0.435 | 0.909 | 0 |
| DBSCAN | 2 | 0.568 | 0.481 | 0.238 | 1 | 0.75 |

### Perfiles encontrados

| cluster | clientes | Recencia (días) | Frecuencia | Monetario (CUP) | segmento |
| --- | --- | --- | --- | --- | --- |
| 0 | 87 | 196 | 1 | 321.7 | Perdidos |
| 1 | 124 | 47 | 5 | 2425.7 | Ocasionales |
| 2 | 68 | 6 | 14 | 11131.6 | Fieles |
| 3 | 121 | 82 | 2 | 1135.6 | En riesgo |

### Estrategias sugeridas

- **Perdidos**: Campaña de recuperación de bajo costo y encuesta breve para entender el motivo de abandono.
- **Ocasionales**: Campañas de frecuencia, recordatorios personalizados y promociones por segunda compra.
- **Fieles**: Programa de puntos, beneficios exclusivos y venta cruzada de mayor valor; son el grupo que sostiene la facturación.
- **En riesgo**: Reactivación con un incentivo relevante y contacto personalizado antes de que migren a perdidos.
