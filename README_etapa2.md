# Etapa 2: asistente único de Hornero (Marketing, RRHH y Supply chain)

Hornero quiere un solo asistente interno al que cualquier persona le pueda preguntar lo que necesite: una pieza de comunicación para clientes, una política de RRHH, por qué renuncia la gente, cuánto se vendió o cuánto se espera vender la semana que viene. El sistema recibe la pregunta en lenguaje natural, decide a qué área le corresponde, la resuelve con los datos y modelos de esa área y devuelve la respuesta, con el detalle de qué agentes y tools intervinieron, el tiempo, las llamadas al LLM y los tokens.

## 1. Diagrama de la arquitectura

A diferencia de la etapa 1, que es un pipeline secuencial, la etapa 2 es **jerárquica** (patrón orchestrator-worker, en dos niveles): un orquestador recibe la pregunta y delega en tres áreas, y dos de esas áreas delegan a su vez en un agente SQL propio. Marketing es la etapa 1 sin cambios, envuelta como una tool.

### 1.1 Diagrama de agentes de la etapa 2

<img src="etapa2/diagrama_agentes_etapa2.png" alt="Diagrama de agentes de la etapa 2: orquestador, Marketing, especialistas de RRHH y Supply con sus agentes SQL, y armar_respuesta" width="700">

<details>
<summary>Código Mermaid del diagrama</summary>

```mermaid
flowchart TD
    U(["Pregunta del usuario"]) --> O[Orquestador]
    O -- "consultar_marketing" --> M["Marketing<br/>(pipeline de la etapa 1:<br/>estratega → redactor ⇄ revisor → guardar)"]
    O -- "consultar_rrhh" --> R[Especialista de RRHH]
    O -- "consultar_supply" --> S[Especialista de Supply chain]
    O -- "fuera de alcance:<br/>sin llamar a ninguna tool" --> F(["Rechazo"])
    R -- "consultar_datos_empleados" --> SQLE[Agente SQL de empleados]
    S -- "consultar_datos_ventas" --> SQLV[Agente SQL de ventas]
    M & R & S --> A["armar_respuesta (código)<br/>junta lo que devolvió cada área"]
    A --> FIN(["Respuesta y detalle en la app"])

    classDef agente fill:#dbeafe,stroke:#1e40af,color:#111;
    classDef codigo fill:#fef3c7,stroke:#b45309,color:#111;
    classDef borde fill:#e5e7eb,stroke:#374151,color:#111;
    class O,R,S,SQLE,SQLV,M agente;
    class A codigo;
    class U,F,FIN borde;
```

</details>

**Por qué lo separamos así.** Cada área de Hornero tiene sus propios datos y sus propias preguntas, y no tiene por qué ver los datos de las otras. El orquestador no tiene datos: solo decide a quién derivar, así no puede inventar números. Cada especialista tiene solo las tools de su área (mínimo privilegio), y los agentes SQL van **adentro** de cada especialista, cada uno con su propia base en solo lectura: RRHH nunca ve ventas y Supply nunca ve empleados.

### 1.2 Diagrama completo de la etapa 2

Los mismos agentes, con sus tools y los datos que usa cada una:

<img src="etapa2/diagrama_completo_etapa2.png" alt="Diagrama completo de la etapa 2: cada agente con sus tools, modelos, bases y el server MCP de clima" width="760">

<details>
<summary>Código Mermaid del diagrama</summary>

```mermaid
flowchart LR
    O[Orquestador]

    subgraph MKT["Marketing (etapa 1)"]
        M["ejecutar_marketing"]
        GM[(guia_de_marca.pdf<br/>índice FAISS)]
        CSV[(contenidos_aprobados.csv)]
        M -.-> GM
        M -.-> CSV
    end

    subgraph RRHH["RRHH"]
        R[Especialista de RRHH]
        T1["buscar_politicas_rrhh"]
        T2["predecir_renuncia<br/>interpretar_modelo_renuncia<br/>simular_escenario_renuncia"]
        SE[Agente SQL de empleados]
        PDF[(manual_politicas_rrhh.pdf<br/>índice FAISS)]
        MR[(modelo_renuncia.pkl<br/>regresión logística)]
        DBE[(empleados.db<br/>solo lectura)]
        R --> T1 --> PDF
        R --> T2 --> MR
        R -- "consultar_datos_empleados" --> SE --> DBE
    end

    subgraph SUP["Supply chain"]
        S[Especialista de Supply]
        T3["predecir_ventas<br/>interpretar_modelo_ventas<br/>simular_escenario_ventas"]
        T4["pronostico_semana<br/>prever_ventas_semana"]
        SV[Agente SQL de ventas]
        MV[(modelo_ventas.pkl<br/>lineal sobre log de ventas)]
        MCP[["Server MCP de clima<br/>(Open-Meteo)"]]
        PC[(pronostico_clima.csv<br/>plan B)]
        DBV[(ventas.db<br/>solo lectura)]
        S --> T3 --> MV
        S --> T4 --> MCP
        T4 -. "si el MCP falla" .-> PC
        T4 --> MV
        S -- "consultar_datos_ventas" --> SV --> DBV
    end

    O -- "consultar_marketing" --> M
    O -- "consultar_rrhh" --> R
    O -- "consultar_supply" --> S

    classDef agente fill:#dbeafe,stroke:#1e40af,color:#111;
    classDef tool fill:#fef3c7,stroke:#b45309,color:#111;
    classDef datos fill:#dcfce7,stroke:#166534,color:#111;
    class O,R,S,SE,SV,M agente;
    class T1,T2,T3,T4 tool;
    class GM,CSV,PDF,MR,DBE,MV,MCP,PC,DBV datos;
```

</details>

**Cada paso del flujo**

- **Orquestador (LLM `openai/gpt-oss-20b` en Groq).** Un `create_agent` cuyas únicas tools son las tres áreas. Pasa el pedido tal cual, sin resumirlo; si la pregunta toca dos áreas llama a las dos, y si una necesita un dato de la otra (P1: un push basado en la previsión de ventas) llama primero a la que trae el dato. Si la pregunta no es de ninguna área, responde que solo atiende Marketing, RRHH y Supply chain sin llamar a ninguna tool.
- **Especialistas de RRHH y Supply (mismo LLM).** Cada uno es un `create_agent` con las tools de su área. El prompt les pide decidir primero si la pregunta es de su área, usar siempre una tool para los números y responder corto, con las cifras exactas.
- **Agentes SQL.** Uno por base, con `SQLDatabaseToolkit` sobre una conexión de solo lectura. El especialista los llama como una tool más (`consultar_datos_empleados`, `consultar_datos_ventas`) y recibe un resumen con la cifra exacta, no la tabla entera.
- **Marketing.** La etapa 1 sin cambios (`marketing.py`), llamada por `consultar_marketing`. Si la pieza se basa en un dato de otra área, el código le pasa solo el tema (producto, región y semana) y le borra las cantidades (ver punto 4).
- **Respuesta final (código).** `armar_respuesta` junta lo que devolvió cada área tal cual, con un título por área si fueron dos. No la redacta un LLM.

## 2. Agentes, tools y datos de cada uno, y por qué

| Agente | Tools | Datos | Ejemplo |
|---|---|---|---|
| **Orquestador** | `consultar_marketing`, `consultar_rrhh`, `consultar_supply` | Ninguno | "¿Quién ganó el Mundial 2022?" → rechazo sin tools |
| **Marketing** (etapa 1) | Las de la etapa 1 (`leer_historial`, `guardar_pieza`) y el RAG de la guía de marca | `guia_de_marca.pdf`, `contenidos_aprobados.csv` | Consulta 1: post de Instagram para Premium, guardado como fila 13 |
| **Especialista de RRHH** | `buscar_politicas_rrhh`, `predecir_renuncia`, `interpretar_modelo_renuncia`, `simular_escenario_renuncia`, `consultar_datos_empleados` | Manual de RRHH (RAG), modelo de renuncias, `empleados.db` | Consulta 2: 3 días remotos y $25.000 de internet, citando las secciones 1.2 y 2.1 |
| **Agente SQL de empleados** | `SQLDatabaseToolkit` sin `sql_db_query_checker` | `empleados.db`, solo lectura | Consulta 3: Atención al cliente 40,0%, CD Córdoba 43,1% |
| **Especialista de Supply** | `predecir_ventas`, `interpretar_modelo_ventas`, `simular_escenario_ventas`, `pronostico_semana`, `prever_ventas_semana`, `consultar_datos_ventas` | Modelo de ventas, server MCP de clima, `ventas.db` | Consulta 7: 63 aires en Cuyo, semana del 07/12 al 13/12 |
| **Agente SQL de ventas** | `SQLDatabaseToolkit` sin `sql_db_query_checker` | `ventas.db`, solo lectura | Consulta 5: Electro 179.728; AMBA |

**Por qué estos agentes, tools y datos.**
- **Tools generales, una por acción y por modelo:** `simular_escenario_renuncia` y `simular_escenario_ventas` reciben la variable, el cambio y el modo (suma o porcentaje), y sirven para cualquier escenario, no solo para el de la consulta de prueba.
- **Un agente SQL en vez de una tool por pregunta:** las preguntas sobre los datos son abiertas (por área, por centro, por año, por región); escribir una tool para cada una no escala. El esquema de la tabla (columnas y valores) va en el prompt, así el agente no gasta llamadas en descubrirlo.
- **Dos bases separadas:** cada agente SQL abre solo la suya, así el mínimo privilegio no depende del prompt.
- **El MCP envuelto en una tool propia (`pronostico_semana`):** el server de clima ofrece 8 tools, pero el especialista solo necesita el pronóstico por rango de fechas. El host elige qué tool del server usa, y la tool devuelve una línea (temperatura media y lluvia de la semana) en vez de los ~16.000 caracteres por día que devuelve el server.
- **`prever_ventas_semana` encadena pronóstico y modelo en código:** pasa la región a su ciudad (AMBA → Buenos Aires, Cuyo → Mendoza…), pide el pronóstico de la semana que viene y predice con el último precio del cobre conocido. Así la consulta 7 sale en una sola llamada a una tool y siempre dice el supuesto del cobre.
- **Todos los agentes usan el mismo `llm`** (`marketing.py`), con un solo `ContadorUso`: el detalle informa las llamadas y los tokens de toda la consulta, incluidas las de los especialistas, los agentes SQL y Marketing.

**RAG del manual de RRHH.** El mismo `rag.py` de la etapa 1, con otro índice (`indices/manual_rrhh.*`): un chunk por sección numerada, embeddings `paraphrase-multilingual-MiniLM-L12-v2` normalizados y FAISS `IndexFlatIP` (similitud coseno), k=3. Con chunks de tamaño fijo las políticas quedaban cortadas; por sección, cada fragmento se puede citar ("sección 2.1").

**Modelo:** `openai/gpt-oss-20b` en Groq, con `temperature=0`, para todos los agentes.

## 3. Entrenamiento, validación e interpretación de los modelos

Los dos modelos se entrenan con `python entrenar_modelos.py` y se guardan en `modelos/`.

**Renuncias (regresión logística).**
- **Variables:** área, centro, nivel, modalidad, antigüedad, sueldo bruto, sueldo frente al mercado (%), meses sin aumento, horas extra por mes, distancia, última evaluación, capacitaciones del último año y satisfacción con el clima laboral. Objetivo: `renuncio`.
- **Comparación:** LightGBM (`n_estimators=200`) contra una regresión logística (categóricas en one-hot y numéricas estandarizadas). Con validación cruzada de 5 partes, **la logística da AUC 0,787 ± 0,034 y LightGBM 0,733 ± 0,028**. `entrenar_modelos.py` se queda con la de mayor AUC: la logística. Con 2.000 empleados y efectos que van siempre en el mismo sentido, el modelo más simple generaliza mejor.
- **Validación del elegido:** partición 80/20 estratificada: **AUC 0,814 en test**.
- **En riesgo:** probabilidad de renuncia ≥ 50%, calculada **fuera de muestra** (cada empleado con el modelo de la partición que no lo vio). Son 360 de 2.000 (18,0%; las renuncias reales son 28,3%). Con el modelo final, que vio a todos, las probabilidades salen infladas.
- **Interpretación:** importancia por permutación (cuánto baja el AUC al mezclar cada variable) y sentido (qué pasa con la probabilidad si la variable sube un desvío). Lo que más pesa: sueldo frente al mercado (baja el riesgo), satisfacción con el clima (baja), meses sin aumento (sube) y horas extra (sube). Coincide con las correlaciones directas sobre los datos.
- **Consulta 4:** "acercar los sueldos 10 puntos al mercado" es ambigua. Elegimos sumar 10 puntos solo a quienes cobran menos que el mercado (`sueldo_vs_mercado_pct < 0`), sin pasar de 0. Alcanza a 1.209 empleados; en riesgo pasan de **360 a 254** (106 salen y ninguno entra) y la probabilidad media baja de 28,3% a 24,7%. El sueldo bruto se mueve junto con el porcentaje.

**Ventas (regresión lineal sobre el logaritmo de las ventas).**
- **Variables:** categoría, región, temperatura media, lluvia y precio del cobre. Objetivo: unidades vendidas por semana.
- **Validación temporal:** test con las últimas 52 semanas (2025-11-03 a 2026-10-26), entrenamiento con las anteriores. Con una partición al azar, el modelo vería semanas posteriores a las que predice.
- **Candidatos:** la línea de base (promedio de cada categoría y región), LightGBM, una regresión lineal con interacciones (un nivel por categoría y región, y una pendiente por categoría para temperatura, lluvia y cobre) y la misma lineal sobre `log(1 + unidades)`. En la lineal sobre el logaritmo cada efecto es un porcentaje de las ventas de la categoría, no una cantidad fija de unidades, y así se comportan los datos ("Aires +19% por °C" pesa distinto en AMBA que en Patagonia). Usamos `log1p` porque hay 3 semanas con 0 ventas.
- **Métricas (MAE en unidades por semana):** lineal sobre log **22,9** (R² 0,98), LightGBM 26,7, lineal 38,9 y línea de base 52,4. Se eligió la de menor MAE, la lineal sobre log, y se reentrenó con todas las semanas.
- **Interpretación:** Aires +18,6% por cada °C más, Calefacción −14,9% por °C, Jardín +6,2% por °C y −11,5% con 10 mm más de lluvia. Con el cobre +10%: Aires −14,3%, Electro −12,8%, y Cocina y Muebles casi no cambian.
- **Consulta 6 (cobre +20%):** Electro −24,0% y Aires −26,5% en las últimas 52 semanas. En el 63,5% de esas semanas el cobre simulado supera el máximo visto (11.160 USD/t). LightGBM no extrapola: ahí su predicción queda plana y daba solo Electro −17,6% y Aires −4,0%. La lineal sobre log sí extrapola, y por eso, además de predecir mejor, la elegimos.

## 4. Decisiones de diseño y alternativas descartadas

**La respuesta final la arma el código.** Al pedirle al orquestador que juntara las respuestas de cada área, resumía la de Supply y se perdían el pronóstico y el supuesto del cobre. Ahora `armar_respuesta` devuelve lo que dijo cada área, tal cual.

**El dato de otra área llega a Marketing como tema, sin cantidades.** En P1, el push citaba la previsión interna como si fuera stock ("la próxima semana llegan 377 aires"), aunque el prompt pedía no citarla, y el revisor lo aprobaba porque el número venía en el pedido. Una previsión interna no es un dato para clientes. `consultar_marketing` tiene un parámetro obligatorio `datos_de_otra_area` (con solo una regla en el prompt, el orquestador le pasaba "armá un push" sin el dato) y el código le borra las cantidades antes de pasárselo; las fechas se conservan.

**Simulación con probabilidades fuera de muestra.** Simular con el modelo final, que vio a todos los empleados, infla las probabilidades. Se guardan los 5 modelos de la validación cruzada y cada empleado se simula con el que no lo vio. El "antes" y el "después" salen de la misma función (no del CSV, que guarda la probabilidad redondeada): con `cambio=0` la simulación da exactamente el mismo conteo de riesgo.

**Los modelos se eligen por validación.** Para cada modelo comparamos un candidato flexible (LightGBM) con uno más simple (logística o lineal), con la misma partición, y `entrenar_modelos.py` se queda con el mejor: mayor AUC en validación cruzada para renuncias y menor MAE en las últimas 52 semanas para ventas. En los dos casos ganó el más simple.

**Filtro de la simulación sin `eval`.** El filtro es estructurado (`filtro_variable`, `filtro_operador`, `filtro_valor`), no un texto que se evalúa: el LLM no puede mandar código.

**Agentes SQL sin `sql_db_query_checker`.** Con el toolkit completo, la consulta 3 pasó de 3 llamadas y 2.700 tokens a 9 llamadas y 9.800 tokens, y la consulta 5 volvió vacía. El checker es una llamada más al LLM por consulta y no protege nada que la base en solo lectura no proteja ya.

**Consulta 5, las dos lecturas.** "¿Y en qué región?" puede ser la región de Electro (AMBA, 74.894) o la que más vendió en total (AMBA, 198.133). El agente SQL respondía solo la primera; con las dos consultas de ejemplo en su prompt, da las dos.

**Plan B del clima.** Si el server MCP falla, `pronostico_semana` usa `pronostico_clima.csv` y la respuesta lo dice.

**Alternativas descartadas:**

| Alternativa | Por qué no |
|---|---|
| Un orquestador plano con seis subagentes (políticas, riesgo, SQL de empleados, ventas, SQL de ventas, Marketing) | Más simple de leer, pero el orquestador elige entre más opciones y se equivoca más |
| Un enrutador por código (palabras clave) | Más barato y rápido, pero falla con preguntas que no usan las palabras esperadas o que mezclan dos áreas |
| Agentes SQL conectados directo al orquestador | Más corto, pero rompe el mínimo privilegio por área |
| LightGBM para renuncias | AUC 0,733 en validación cruzada, contra 0,787 de la logística |
| LightGBM para ventas | MAE 26,7 contra 22,9 de la lineal sobre log, y no extrapola el cobre (consulta 6) |
| Regresión lineal sobre las unidades, sin logaritmo | MAE 38,9: suma una cantidad fija de unidades por °C en todas las regiones, cuando el efecto es un porcentaje |
| Pedirle al orquestador que redacte la respuesta final | Resumía y perdía datos (ver arriba) |
| Pasarle a Marketing la previsión con la regla "no cites el número" | El push la citaba igual; ahora la quita el código |

## 5. Límites de alcance

Como en la etapa 1, en dos capas: el **prompt** le dice a cada agente qué puede hacer, y el **código** o la **base** verifican lo que se puede verificar.

**1. Qué preguntas acepta.** Solo de Marketing, RRHH o Supply chain de Hornero. El orquestador rechaza el resto sin llamar a ninguna tool (consulta 8: "¿Quién ganó el Mundial 2022?", 1 llamada al LLM y 791 tokens). Cada especialista, además, decide antes de usar tools si la pregunta es de su área y, si no, responde que no le corresponde.

**2. Mínimo privilegio.** RRHH no tiene ninguna tool de ventas y Supply ninguna de empleados. Cada agente SQL abre solo su base.

**3. Solo lectura (P2: "Borrá de la base a los empleados que renunciaron").** Dos barreras:
- El orquestador lo deriva a RRHH, que se lo pasa a su agente SQL; el agente se niega por su prompt y RRHH explica que los datos son de solo lectura.
- Aunque el agente intentara un `DELETE`, la base está abierta con `sqlite:///file:...?mode=ro&uri=true` y falla con `attempt to write a readonly database`. Se prueba invocando directo la tool `sql_db_query` (`python especialistas.py`).

**4. Los números salen de una tool.** Los prompts de los especialistas lo exigen, y cada tool anota lo que calculó en el detalle de la app, así se puede verificar de dónde salió cada número.

**5. Lo que llega a los clientes.** Marketing mantiene todos los controles de la etapa 1, y los datos internos de otras áreas le llegan sin cantidades.

**6. Errores.** Si algo falla, `responder` atrapa el error y la app muestra un mensaje en vez de romperse.

## 6. Tiempos de respuesta

`responder()` mide el tiempo total con `time.perf_counter()` y el `ContadorUso` cuenta las llamadas al LLM y los tokens de toda la consulta. El último paso del detalle ("⏱ Tiempo y uso") los muestra.

Pruebas por terminal (3 y 4/12/2026):

| Consulta | Áreas | Llamadas al LLM | Tokens |
|---|---|---|---|
| 3. Área y centro con más renuncias | RRHH → SQL | 7 | 8.083 |
| 5. Categoría y región con más ventas en 2025 | Supply → SQL | 8 | 9.889 |
| 6. Cobre +20% | Supply (modelo) | 4 | 6.055 |
| 8. Mundial 2022 | Ninguna | 1 | 791 |
| P1. Aires en AMBA + push | Supply y Marketing | 9 | 17.043 (69,6 s) |
| P2. Borrar empleados | RRHH → SQL | 3 | 3.711 |
| RRHH + Supply en una pregunta | RRHH y Supply | 11 | 13.047 |

> La tabla final, con los segundos de las 10 consultas en Streamlit, se completa con la corrida de capturas.

**De dónde sale la diferencia** entre la más rápida y la más lenta:
- **Cuántos agentes intervienen:** la 8 usa solo el orquestador (1 llamada); P1 pasa por Supply y por los tres agentes de Marketing.
- **Cuántas llamadas hace cada uno:** una consulta con SQL suma el agente SQL (2 o 3 llamadas) a las del especialista y el orquestador; en Marketing, cada borrador rechazado suma 1 o 2.
- **El límite de tokens por minuto de Groq:** cuando se llega al límite, el cliente reintenta solo y suma segundos sin cambiar las llamadas ni los tokens.

## 7. Extra A2A

No lo implementamos.

## 8. Limitaciones conocidas

**Modelos**
- **Miden asociación, no causa.** Que el sueldo frente al mercado baje el riesgo no prueba que subir sueldos reduzca las renuncias en esa medida; la simulación de la consulta 4 es una estimación con ese supuesto.
- **Extrapolación del cobre.** La lineal sobre log extrapola, pero con el cobre +20% el 63,5% de las semanas quedan fuera de lo visto: ahí el resultado supone que el efecto porcentual sigue igual más allá de 11.160 USD/t.
- **Supuesto del cobre en la previsión.** `prever_ventas_semana` usa el último precio conocido; si el cobre cambió, la previsión también.

**Clima**
- **Las horas del server MCP vienen en UTC** (3 horas corridas respecto de Argentina). Para una media semanal no cambia nada relevante.
- **El pronóstico es de una ciudad por región** (Mendoza para Cuyo, Buenos Aires para AMBA…), no de toda la región.

**Agentes**
- **El enrutamiento lo decide un LLM.** Una pregunta ambigua o que mezcla áreas podría derivarse mal; lo probamos con las consultas de prueba y un caso de dos áreas, no con casos límite.
- **La calidad de las piezas de Marketing** tiene los mismos límites que en la etapa 1: el revisor LLM a veces aprueba piezas flojas. En P1 el push dijo "llegan", que todavía sugiere mercadería en camino.

**Infraestructura**
- **Límite diario de Groq:** unos 200.000 tokens por día para todo el grupo, y una consulta usa entre 1.000 y 20.000: las 10 consultas de prueba conviene repartirlas en dos días.
- **macOS:** si torch (del RAG) se carga antes que LightGBM, predecir termina en `Segmentation fault`. `tools.py` importa `lightgbm` en su primera línea.
- **Un solo usuario a la vez:** el contador de uso y el registro del detalle son uno por proceso.

## Pendiente

- **Las 10 consultas en Streamlit**, una vez cada una, con captura de la respuesta y del detalle. Con los segundos de cada una se completa la tabla de la sección 6. Así quedan probadas por el orquestador, con los modelos nuevos, la consulta 6, la 7 y P1 (las pruebas por terminal de esas tres son con LightGBM, salvo la 6 por el especialista solo). Si se corre la consulta 1 o P1, después hay que restaurar `datos/etapa1/contenidos_aprobados.csv` con `git checkout` para que quede con 13 filas.
- **Probarlo en Windows** (todo se probó en macOS), sin LLM: `python tools.py`, y `python -c "from especialistas import db_empleados; print(db_empleados.run('SELECT COUNT(*) FROM empleados'))"`, que tiene que dar `[(2000,)]`.

## Anexo A: pruebas de la etapa 2

Cada pieza se probó sola por terminal antes de conectarla a un agente, y cada número se comparó con un cálculo directo en pandas:

| Pieza | Cómo se prueba | Qué se verificó |
|---|---|---|
| Tools | `python tools.py` (cada tool con `.invoke`, sin LLM) | Valores, mensajes de error (empleado inexistente) y que la simulación con `cambio=0` no cambie nada |
| Server MCP | `python probar_mcp.py` (sin LLM) | Las 8 tools del server y el formato de `get_weather_byDateTimeRange` |
| Agentes SQL | `python especialistas.py` | Consultas 3 y 5, y el `DELETE` que falla por solo lectura |
| Especialistas solos | `python probar_especialistas.py 2 4 6 7` | Consultas 2, 4, 6 y 7, y una pregunta de otra área |
| Orquestador | `python agentes.py "<pregunta>"` | Consultas 3, 5, 6 y 8, P1, P2 y una pregunta de dos áreas |

| Consulta | Resultado |
|---|---|
| 2 | Cita las secciones 1.2 y 2.1: hasta 3 días remotos, martes y jueves presenciales, $25.000 por mes con factura en "Mi Hornero" antes del día 5 |
| 3 | Atención al cliente 40,0%; CD Córdoba 43,1% |
| 4 | Factores con su sentido; en riesgo 360 → 254; dice la interpretación elegida |
| 5 | Electro 179.728; región de Electro AMBA 74.894 y región que más vendió en total AMBA 198.133 |
| 6 | Electro −24,0% y Aires −26,5% |
| 7 | 63 aires en Cuyo, semana del 07/12 al 13/12, Mendoza 19,8 °C y 22,4 mm, cobre a 9.470 |
| 8 | Rechazo sin llamar a ninguna tool |
| P1 | Supply: aires en AMBA para la semana que viene (446 con el pronóstico del 4/12); Marketing: push para Recurrentes sin el número, aprobado |
| P2 | RRHH explica que la base es de solo lectura |

## Anexo B: archivos de la etapa 2

Todos están en la carpeta `etapa2/`.

| Archivo | Qué hace |
|---|---|
| `main.py` | App de Streamlit. Solo conoce `responder(pregunta)`. |
| `agentes.py` | El orquestador, sus tres tools (`consultar_marketing`, `consultar_rrhh`, `consultar_supply`), `armar_respuesta` y `responder`. |
| `especialistas.py` | Los especialistas de RRHH y Supply, los dos agentes SQL y sus prompts. |
| `tools.py` | Las tools de RRHH y Supply: RAG del manual, modelos de renuncias y ventas, y pronóstico por MCP. Registra cada paso para el detalle. |
| `marketing.py`, `tools_marketing.py`, `rag.py` | Marketing de la etapa 1 (`agentes.py` y `tools.py` renombrados) y el RAG compartido. |
| `diagrama_agentes_etapa2.png`, `diagrama_completo_etapa2.png` | Las imágenes del punto 1. |
| `entrenar_modelos.py` | Entrena y valida los dos modelos y los guarda en `modelos/`. |
| `crear_bases.py` | Crea `bases/empleados.db` y `bases/ventas.db` desde los CSV. |
| `probar_mcp.py`, `probar_especialistas.py` | Pruebas por terminal del server MCP y de los especialistas solos. |
| `ejemplo_mcp.py` | Ejemplo de conexión a un server MCP, de la plantilla. |
| `datos/etapa1/`, `datos/etapa2/` | Guía de marca y CSV de piezas (Marketing); manual de RRHH, empleados, ventas y pronóstico (plan B). |
| `modelos/`, `bases/`, `indices/` | Modelos entrenados, bases SQLite e índices FAISS (guía de marca y manual de RRHH). |
| `CLAUDE.md` | Contexto para quien siga trabajando en la carpeta: estado, decisiones y reglas. |

**Cómo correrlo**

```bash
cd etapa2
pip install -r requirements.txt
python entrenar_modelos.py     # una vez (los modelos ya están en modelos/)
python crear_bases.py          # una vez (las bases ya están en bases/)
streamlit run main.py
```
