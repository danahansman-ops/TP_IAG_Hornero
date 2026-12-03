# Etapa 2: asistente único de Hornero (Marketing, RRHH y Supply chain)

Contexto para quien trabaje en esta carpeta (personas o asistentes de código como Claude Code). El plan es la
"Guía de la Etapa 2" (Dana, 1/12). Acá está lo construido y lo que cambió respecto de la guía.

## Estado

| Paso | Estado | Archivos |
|---|---|---|
| 0 · Carpeta etapa2 con Marketing | Hecho y probado | `marketing.py`, `tools_marketing.py`, `rag.py`, `datos/etapa1/`, `indices/` |
| 1 · RAG del manual de RRHH | Hecho y probado | `tools.py` (`buscar_politicas_rrhh`) |
| 2 · Modelo de renuncias | Hecho y probado | `entrenar_modelos.py`, `tools.py`, `modelos/` |
| 3 · Modelo de ventas | Hecho y probado | `entrenar_modelos.py`, `tools.py`, `modelos/` |
| 4 · Agentes SQL | Hecho y probado | `crear_bases.py`, `especialistas.py`, `bases/` |
| 5 · MCP de clima | Hecho y probado | `tools.py` (`pronostico_semana`, `prever_ventas_semana`) |
| 6 · Especialistas RRHH y Supply | Pendiente | `especialistas.py` |
| 7 · Orquestador y `responder()` | Pendiente | `agentes.py` (hoy es la plantilla) |

## Cómo correrlo

```bash
cd etapa2
pip install -r requirements.txt       # el venv de la etapa 1 ya tiene todo
python entrenar_modelos.py            # una vez: modelos/ (ya están subidos)
python crear_bases.py                 # una vez: bases/ (ya están subidas)
python especialistas.py               # prueba de los agentes SQL (gasta unos 6.000 tokens)
```

## Números obtenidos (para el informe)

- **Renuncias** (LightGBM): AUC 0,77 en test (80/20 estratificado) y 0,76 ± 0,03 con validación cruzada de 5
  partes. En riesgo (probabilidad fuera de muestra ≥ 50%): 369 de 2.000 (18,4%; renuncias reales 28,3%).
  Variables que más pesan: satisfacción con el clima (baja el riesgo), sueldo frente al mercado (baja), meses
  sin aumento (sube), horas extra (sube). Coincide con las correlaciones de control.
- **Consulta 4** (interpretación elegida: +10 puntos solo a quienes cobran menos que el mercado, sin pasar de 0):
  1.209 empleados alcanzados; en riesgo 369 → 260 (121 salen, 12 entran); probabilidad media 27,4% → 23,6%.
- **Ventas**: test con las últimas 52 semanas (2025-11-03 a 2026-10-26). MAE: LightGBM 26,4, línea de base
  52,4, lineal con interacciones 96,9 unidades por semana. Se eligió LightGBM (R² 0,98).
  Aires +18% por °C, Calefacción −14% por °C, Jardín +6% por °C y −10% con +10 mm de lluvia.
- **Consulta 6** (cobre +20%): Electro −17,9% y Aires −7,6% en las 52 semanas. En el 63,5% de esas semanas el
  cobre simulado supera el máximo visto (11.160): solo en las 19 semanas dentro del rango, Electro −20,6% y
  Aires −10,3%. Es decir, el efecto con todas las semanas está subestimado.
- **Consulta 7** (corrida del 3/12/2026): semana del 07/12 al 13/12, Mendoza 20,4 °C y 13,6 mm → 76 aires en
  Cuyo, con el cobre a 9.470 (último conocido).

## Cambios respecto de la guía

1. **Contador de uso (paso 7).** `ejecutar_marketing()` llama a `contador_uso.reiniciar()`. Si el orquestador
   comparte ese contador, llamar a Marketing a mitad de una consulta borra lo contado hasta ahí.
   `consultar_marketing` tiene que guardar los valores antes y sumarlos después. Los especialistas y los
   agentes SQL usan el `llm` de `marketing.py`, así hay un solo contador.
2. **Simulación de renuncias con probabilidades fuera de muestra (paso 2).** La guía calcula las
   probabilidades con `cross_val_predict` para contar quiénes están en riesgo, pero simula con el modelo final,
   que vio a todos. Entonces el "antes" de la simulación no coincidiría con ese conteo. Se guardan los 5 modelos
   de las particiones y cada empleado se simula con el modelo que no lo vio: con `cambio=0` la simulación da
   exactamente los mismos números que el conteo (369).
3. **Variables atadas en los dos sentidos.** Subir `sueldo_bruto` mueve `sueldo_vs_mercado_pct` (como dice la
   guía) y acercar `sueldo_vs_mercado_pct` también sube `sueldo_bruto`.
4. **Filtro de la simulación sin `eval`.** El filtro es estructurado (`filtro_variable`, `filtro_operador`,
   `filtro_valor`), no un texto que se evalúa: el LLM no puede mandar código.
5. **Cobre (paso 3).** La lineal con interacciones perdió por mucho (MAE 96,9), así que queda LightGBM con
   su límite. `simular_escenario_ventas` informa además el efecto solo en las semanas donde el cobre simulado
   sigue dentro de lo visto, y avisa cuántas quedan afuera.
6. **Ruta de las bases (paso 4).** `sqlite:///file:bases/empleados.db?mode=ro&uri=true` depende de la carpeta
   desde donde se corre. Se usa la ruta absoluta como URI (`Path.as_uri()`), que además funciona con espacios
   en la ruta. Se sacó `sql_db_query_checker` del toolkit: es una llamada más al LLM por consulta.
7. **Solo lectura, dos barreras (paso 4).** Ante "borrá los empleados que renunciaron", el agente SQL se niega
   por su prompt y nunca llega a la base. La prueba de la base va aparte (`python especialistas.py`):
   un `DELETE` directo falla con `attempt to write a readonly database`. Para P2 conviene mostrar las dos.
8. **MCP (paso 5).** `get_weather_byDateTimeRange` devuelve unos 100 KB de texto (instrucciones para un LLM
   con el JSON de las horas en el medio). La tool saca el JSON y resume en una línea. Las horas vienen en UTC
   (3 horas corridas respecto de Argentina): para una media semanal no cambia nada relevante. Los nombres con
   tilde (Córdoba, Neuquén) funcionan. El plan B (`pronostico_clima.csv`) entra solo si el MCP falla, y la
   respuesta lo dice.
9. **Consulta 5, las dos lecturas.** El agente SQL respondió solo la región de Electro (AMBA, 74.894) y no la
   región que más vendió en total (AMBA, 198.133), aunque el prompt lo pide. Reforzarlo en el especialista de
   Supply (paso 6).
10. **macOS: LightGBM antes que torch.** Si torch (sentence-transformers, del RAG) se carga primero, predecir
    con LightGBM termina en `Segmentation fault`. `tools.py` importa `lightgbm` en su primera línea y
    `especialistas.py` importa `tools` primero. Cualquier archivo nuevo que use los modelos tiene que respetarlo.
11. **Índices.** `etapa2/indices/` estaba en `.gitignore`; ahora se sube, igual que el de la etapa 1.

## Reglas que no hay que romper

- **Contrato con `main.py`:** `responder(pregunta)` devuelve `{"respuesta": str, "detalle": [{"titulo", "contenido"}]}`.
- **Los números salen de una tool**, nunca de la memoria del LLM. Las tools anotan lo que calcularon en
  `tools.PASOS` (lo que va a mostrar "Ver detalle"): el orquestador lo vacía al empezar cada consulta.
- **Mínimo privilegio:** RRHH no ve ventas y Supply no ve empleados; cada agente SQL abre solo su base, en solo
  lectura.
- `datos/etapa1/contenidos_aprobados.csv` arranca con las 12 filas de la etapa 1; la consulta 1 de la etapa 2
  agrega la fila 13.
