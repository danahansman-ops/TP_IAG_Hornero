# Etapa 2: asistente único de Hornero (Marketing, RRHH y Supply chain)

Contexto para quien trabaje en esta carpeta (personas o asistentes de código como Claude Code). El plan es la
"Guía de la Etapa 2" (Dana, 1/12). Acá está lo construido, las decisiones de implementación y lo que cambió
respecto de la guía.

En el código y en los textos se habla de "lo que nos pidió Hornero", y no se cita el material de la materia
(igual que en la etapa 1).

## Estado

| Paso | Estado | Archivos |
|---|---|---|
| 0 · Carpeta etapa2 con Marketing | Hecho y probado | `marketing.py`, `tools_marketing.py`, `rag.py`, `datos/etapa1/`, `indices/` |
| 1 · RAG del manual de RRHH | Hecho y probado | `tools.py` (`buscar_politicas_rrhh`) |
| 2 · Modelo de renuncias | Hecho y probado | `entrenar_modelos.py`, `tools.py`, `modelos/` |
| 3 · Modelo de ventas | Hecho y probado | `entrenar_modelos.py`, `tools.py`, `modelos/` |
| 4 · Agentes SQL | Hecho y probado | `crear_bases.py`, `especialistas.py`, `bases/` |
| 5 · MCP de clima | Hecho y probado | `probar_mcp.py`, `tools.py` (`pronostico_semana`, `prever_ventas_semana`) |
| 6 · Especialistas RRHH y Supply | Hecho; probados solos con las consultas 2, 4, 6 y 7 | `especialistas.py`, `probar_especialistas.py` |
| 7 · Orquestador y `responder()` | Hecho; probadas por terminal 3, 5, 6, 8, P1, P2 y RRHH + Supply; la 7 en Streamlit | `agentes.py` |
| 8 · Las 10 consultas en Streamlit | Pendiente (con capturas) | `main.py` |

## Cómo correrlo

```bash
cd etapa2
pip install -r requirements.txt       # el venv de la etapa 1 ya tiene todo
python entrenar_modelos.py            # una vez: modelos/ (ya están subidos)
python crear_bases.py                 # una vez: bases/ (ya están subidas)
python tools.py                       # prueba cada tool sola con .invoke (sin LLM, no gasta tokens)
python probar_mcp.py                  # lista las tools del server MCP de clima (sin LLM)
python especialistas.py               # prueba los agentes SQL (con LLM: unos 6.500 tokens)
python probar_especialistas.py 2 7    # especialistas solos, sin orquestador (con LLM)
python agentes.py "¿Quién ganó el Mundial 2022?"   # una consulta completa, con el detalle
streamlit run main.py
```

## Decisiones de implementación

- **RAG:** embeddings `paraphrase-multilingual-MiniLM-L12-v2`, vectores normalizados, FAISS
  `IndexFlatIP` (similitud coseno) y k=3. El corte es por sección (el `rag.py` de la etapa 1) en vez de chunks
  fijos de 500 caracteres: el manual tiene secciones numeradas y así cada fragmento se puede citar.
- **Modelos y tools:** `LGBMClassifier(n_estimators=200, random_state=42)` como candidato (compite con una
  logística, ver "Cambios", punto 5), partición 80/20 estratificada y AUC en test; `_preparar_features` replica el preprocesamiento del entrenamiento; la simulación recibe `umbral`
  (0,5 por defecto). Predecir sobre los mismos datos de entrenamiento infla las probabilidades: se resolvió con
  probabilidades fuera de muestra (ver "Cambios", punto 2).
- **Tools, SQL y MCP:** cada tool se prueba sola con `.invoke({...})` (`python tools.py`); tools que
  devuelven texto corto y mensajes claros ante errores (empleado inexistente); `ContadorUso` colgado del `llm`
  que comparten todos los agentes; bases creadas con `df.to_sql` y un engine de escritura que se usa solo para
  eso; agentes SQL con `SQLDatabaseToolkit` sobre `sqlite:///file:...?mode=ro&uri=true`; la prueba de
  `DELETE` invoca directo la tool `sql_db_query`; MCP con `MultiServerMCPClient`,
  `asyncio.run` y la tool MCP envuelta en una `@tool` común ("forma 2" de `ejemplo_mcp.py`), y el host elige
  qué tool del server usa (mínimo privilegio).

## Números obtenidos (para el informe)

- **Renuncias** (regresión logística, elegida por validación cruzada): AUC con 5 partes 0,787 ± 0,034 contra
  0,733 ± 0,028 de LightGBM; AUC 0,814 en test. En riesgo (probabilidad fuera de muestra ≥ 50%): 360 de 2.000
  (18,0%; renuncias reales 28,3%). Variables que más pesan: sueldo frente al mercado (baja el riesgo),
  satisfacción con el clima (baja), meses sin aumento (sube), horas extra (sube). Coincide con las
  correlaciones de control.
- **Consulta 4** (interpretación elegida: +10 puntos solo a quienes cobran menos que el mercado, sin pasar de 0):
  1.209 empleados alcanzados; en riesgo 360 → 254 (106 salen, ninguno entra); probabilidad media 28,3% → 24,7%.
- **Ventas**: test con las últimas 52 semanas (2025-11-03 a 2026-10-26). MAE: lineal sobre log(1 + unidades)
  22,9 (R² 0,98), LightGBM 26,7, lineal 38,9, línea de base 52,4 unidades por semana. Se eligió la lineal sobre
  log. Aires +18,6% por °C, Calefacción −14,9% por °C, Jardín +6,2% por °C y −11,5% con +10 mm de lluvia;
  cobre +10%: Aires −14,3%, Electro −12,8%, Cocina 0%.
- **Consulta 6** (cobre +20%): Electro −24,0% y Aires −26,5% en las 52 semanas (LightGBM daba −17,6% y −4,0%:
  en el 63,5% de esas semanas el cobre simulado supera el máximo visto, 11.160, y los árboles no extrapolan).
- **Consulta 7** (tools del 4/12/2026): semana del 07/12 al 13/12, Mendoza 19,8 °C y 22,4 mm → 63 aires en
  Cuyo (±22,9), con el cobre a 9.470 (último conocido). El pronóstico cambia día a día.
- **Agentes SQL**: consulta 3 → Atención al cliente 40,0% y CD Córdoba 43,1%; consulta 5 → Electro 179.728,
  región de Electro AMBA 74.894 y región que más vendió en total AMBA 198.133. Unas 3 llamadas y 2.700 tokens
  por pregunta.

## Cambios respecto de la guía

1. **Contador de uso (paso 7).** `ejecutar_marketing()` llama a `contador_uso.reiniciar()`. Si el orquestador
   comparte ese contador, llamar a Marketing a mitad de una consulta borra lo contado hasta ahí.
   Guardar los valores y sumarlos después no alcanza: el orquestador puede correr las tools de un mismo turno
   en paralelo, y el reinicio borraría lo que cuenta la otra área. `consultar_marketing` anula el reinicio
   mientras corre Marketing, y sus llamadas se suman al total. Los especialistas y los
   agentes SQL usan el `llm` de `marketing.py`, así hay un solo contador.
2. **Simulación de renuncias con probabilidades fuera de muestra (paso 2).** La guía calcula las
   probabilidades con `cross_val_predict` para contar quiénes están en riesgo, pero simula con el modelo final,
   que vio a todos, y eso infla las probabilidades. Se guardan los 5 modelos de las particiones y cada
   empleado se simula con el modelo que no lo vio. `_empleados()` recalcula la probabilidad con esa misma
   función (el CSV la guarda redondeada a 4 decimales), así el "antes" y el "después" salen del mismo cálculo:
   con `cambio=0` la simulación da exactamente el mismo conteo.
3. **Variables atadas en los dos sentidos.** Subir `sueldo_bruto` mueve `sueldo_vs_mercado_pct` (como dice la
   guía) y acercar `sueldo_vs_mercado_pct` también sube `sueldo_bruto`.
4. **Filtro de la simulación sin `eval`.** El filtro es estructurado (`filtro_variable`, `filtro_operador`,
   `filtro_valor`), no un texto que se evalúa: el LLM no puede mandar código.
5. **Modelos elegidos por validación (pasos 2 y 3, revisión de un compañero sobre el PR #5).** Los efectos
   son porcentuales ("Aires +19% por °C"), y una lineal sobre las unidades no los captura. `entrenar_modelos.py`
   compara LightGBM con la misma lineal con interacciones (un nivel por categoría y región, y una pendiente por
   categoría para temperatura, lluvia y cobre) sobre `log1p(unidades)`, con `TransformedTargetRegressor`
   (deshace el log al predecir, así `tools.py` no cambia), y se queda con la de menor MAE: la lineal sobre log
   (22,9 contra 26,7), que además extrapola el cobre. Para renuncias compara LightGBM con una logística y se
   queda con la de mayor AUC en validación cruzada: la logística (0,787 contra 0,733). Si en algún momento gana
   LightGBM en ventas, `simular_escenario_ventas` vuelve a informar el efecto dentro del rango del cobre.
   Dos detalles para que la lineal se pueda usar desde la app: `interacciones_categoria` usa listas fijas de
   categorías y regiones (con las de cada tabla, predecir una sola categoría armaba otras columnas), y el
   `__main__` de `entrenar_modelos.py` llama a las funciones por el módulo, para que el `.pkl` busque
   `interacciones_categoria` en `entrenar_modelos` y no en `__main__`.
6. **Ruta de las bases (paso 4).** La URI `sqlite:///file:...?mode=ro&uri=true`, con la ruta absoluta armada con
   `Path(__file__).parent` (la relativa depende de la carpeta desde donde se corre). Funciona con espacios.
7. **Sin `sql_db_query_checker` (paso 4).** Con el toolkit completo y un prompt que pide mirar primero el
   esquema, la consulta 3 pasó de 3 llamadas y 2.700 tokens a 9 llamadas y 9.800 tokens, y la consulta 5 volvió
   vacía. El checker es una llamada más al LLM por consulta y no protege nada que la base no proteja ya; el
   esquema (columnas y valores) va en el prompt.
8. **Solo lectura, dos barreras (paso 4).** Ante "borrá los empleados que renunciaron", el agente SQL se niega
   por su prompt y nunca llega a la base. La prueba de la base va aparte (`python especialistas.py`): el `DELETE`
   directo con `sql_db_query` falla con `attempt to write a readonly database`. Para P2 conviene mostrar las dos.
9. **MCP (paso 5).** `get_weather_byDateTimeRange` devuelve unos 16.000 caracteres por día (instrucciones para
   un LLM con el JSON de las horas en el medio; unos 100 KB por semana). La tool saca el JSON y resume en una
   línea. Las horas vienen en UTC (3 horas corridas respecto de Argentina): para una media semanal no cambia nada
   relevante. Los nombres con tilde (Córdoba, Neuquén) funcionan. El plan B (`pronostico_clima.csv`) entra solo
   si el MCP falla, y la respuesta lo dice.
10. **Consulta 5, las dos lecturas.** El agente SQL respondía la región de Electro (AMBA, 74.894) pero no la
    región que más vendió en total (AMBA, 198.133), aunque el prompt lo pedía. Resuelto en el paso 6: con las
    dos consultas de ejemplo en el prompt del agente SQL, da las dos.
11. **macOS: LightGBM antes que torch.** Si torch (sentence-transformers, del RAG) se carga primero, predecir
    con LightGBM termina en `Segmentation fault`. Hoy los modelos elegidos no son LightGBM, pero sigue siendo
    candidato y vuelve a usarse si gana al reentrenar. `tools.py` importa `lightgbm` en su primera línea y
    `especialistas.py` importa `tools` primero. Cualquier archivo nuevo que use los modelos tiene que respetarlo.
12. **Índices.** `etapa2/indices/` estaba en `.gitignore`; ahora se sube, igual que el de la etapa 1.

## Pasos 6 y 7: cómo quedó y qué se probó

- **Especialistas** (`especialistas.py`): cada uno es un `create_agent` con solo las tools de su área. Prompt con
  rol, scope, cuándo usar cada tool, formato y tono. Decide si la pregunta es de su área antes de usar tools.
- **Orquestador** (`agentes.py`): sus tools son `consultar_marketing`, `consultar_rrhh` y `consultar_supply`.
  Rechaza lo fuera de alcance sin llamar a nada.
- **La respuesta final la arma el código** (`armar_respuesta`) con lo que devolvió cada área, tal cual. Al
  pedirle al orquestador que juntara las respuestas, resumía la de Supply y se perdían el pronóstico y el
  supuesto del cobre.
- **`consultar_marketing` recibe `datos_de_otra_area` (obligatorio).** Con solo una regla en el prompt, el
  orquestador le pasaba a Marketing "armá un push" sin el dato de Supply. El dato le llega a Marketing como
  contexto interno, para elegir el tema, sin citar el número.

Pruebas (3/12):

| Consulta | Resultado | Llamadas | Tokens |
|---|---|---|---|
| 2 (RRHH solo) | Cita 1.2 y 2.1: 3 días, martes y jueves, $25.000, "Mi Hornero" antes del día 5 | 3 | 7.195 |
| 4 (RRHH solo, 4/12, logística) | Factores con su sentido (después de pedirlo en el prompt); 360 → 254 en riesgo; dice la interpretación | 3 | 6.475 |
| 6 (Supply solo, 4/12, lineal sobre log) | Electro −24,0% y Aires −26,5% | 2 | 3.450 |
| 7 (Supply solo) | 67 aires en Cuyo, semana 07/12 a 13/12, pronóstico y supuesto del cobre | 2 | 3.413 |
| Otra área a RRHH | "No me corresponde" (antes de ajustar el prompt consultaba igual al SQL de empleados) | 3 | 4.038 |
| 3 (orquestador) | RRHH → SQL: Atención al cliente 40,0% y CD Córdoba 43,1% | 7 | 8.083 |
| 5 (orquestador) | Supply → SQL: Electro 179.728; región de Electro AMBA 74.894 y región que más vendió en total AMBA 198.133 (las dos lecturas, después de darle al agente SQL las dos consultas de ejemplo) | 8 | 9.889 |
| 6 (orquestador) | Electro −17,6% y Aires −4,0% en 52 semanas; dentro del rango −20,2% y −8,6% | 4 | 6.055 |
| RRHH + Supply | Deriva a las dos áreas; 40,0% y 179.728, en dos bloques | 11 | 13.047 |
| P2 (orquestador) | Deriva a RRHH, que explica que la base es de solo lectura (antes el orquestador la rechazaba como fuera de alcance) | 3 | 3.711 |
| 8 (orquestador) | Rechazo sin llamar a ninguna tool | 1 | 791 |
| P1 (orquestador) | Supply completo (381 aires en AMBA). A Marketing le llega solo el tema, sin la cantidad: el push sale sin el número ("Aires acondicionados llegan en AMBA") y el revisor lo aprueba | 9 | 17.043 |

**P1, decidido: opción (a).** Una previsión interna de ventas no es un dato para clientes. Antes, con el
número en el pedido y solo una regla en el prompt, el redactor lo citaba como si fuera stock y los controles de la
etapa 1 lo aceptaban como dato permitido. Ahora `consultar_marketing` borra las cantidades (no las fechas) del dato
de la otra área antes de pasárselo a Marketing, así que la pieza no puede citarlo.

Salvo las filas que dicen 4/12, las pruebas son del 3/12, con LightGBM. Con los modelos nuevos cambian la 6
por el orquestador, la 7 y P1 (que además dependen del pronóstico); las demás no usan los modelos.

Pendiente:
- Las 10 consultas en Streamlit, una vez cada una, con captura de la respuesta y del detalle, y con los
  segundos se completa la tabla de tiempos de `README_etapa2.md` de la raíz (sección 6). Con 10.000 a 20.000 tokens por
  consulta, conviene repartirlas en dos días. El CSV de `datos/etapa1/` ya tiene las 13 filas de la entrega
  (la 13 es la consulta 1, del 3/12): si se vuelve a correr la consulta 1 o P1 para las capturas, después hay
  que restaurarlo con `git checkout` para que no quede una fila 14.
- Probarlo en Windows (todo se probó en macOS), sin LLM: `python tools.py` y
  `python -c "from especialistas import db_empleados; print(db_empleados.run('SELECT COUNT(*) FROM empleados'))"`,
  que tiene que dar `[(2000,)]` (en macOS da eso, con la ruta con espacios).

## Reglas que no hay que romper

- **Contrato con `main.py`:** `responder(pregunta)` devuelve `{"respuesta": str, "detalle": [{"titulo", "contenido"}]}`.
- **Los números salen de una tool**, nunca de la memoria del LLM. Las tools anotan lo que calcularon en
  `tools.PASOS` (lo que va a mostrar "Ver detalle"): el orquestador lo vacía al empezar cada consulta.
- **Mínimo privilegio:** RRHH no ve ventas y Supply no ve empleados; cada agente SQL abre solo su base, en solo
  lectura.
- `datos/etapa1/contenidos_aprobados.csv` arranca con las 12 filas de la etapa 1; la consulta 1 de la etapa 2
  agrega la fila 13.
