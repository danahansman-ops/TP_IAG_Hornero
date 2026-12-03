# Etapa 1: Marketing, generación de contenido con agentes secuenciales

Marketing produce cada semana posts, emails y mensajes para distintos segmentos, en un proceso manual: alguien define qué comunicar, otra persona lo escribe y una tercera revisa que cumpla la guía de marca. El sistema reproduce ese recorrido a partir de un pedido en lenguaje natural y devuelve una pieza de texto lista para publicar: copy, asunto o hashtags según el canal, y una línea con la imagen sugerida.

## 1. Diagrama de la arquitectura

Es un pipeline de tres agentes en secuencia, armado con un `StateGraph` de LangGraph, más un paso de guardado que es código y no un agente. Cada nodo lee y escribe un estado compartido (`EstadoMarketing`).

### 1.1 Diagrama de agentes de la etapa 1

El grafo, tal como lo dibuja LangGraph:

<img src="etapa1/grafo_etapa1.png" alt="Grafo de la etapa 1: start → estratega → redactor ⇄ revisor → guardar → end" width="340">

**Por qué lo separamos así.** Copiamos el proceso manual que hoy hace Marketing: alguien define qué comunicar y cómo, otra persona lo escribe y una tercera revisa que cumpla la guía de marca. Cada agente tiene una sola tarea, un prompt corto y solo los datos que necesita para esa tarea. Así las reglas no compiten entre sí en un mismo prompt (con un solo agente que hace todo, el prompt mezcla reglas de tareas distintas), quien revisa no es el mismo que escribió, y si algo sale mal se ve en qué paso fue.

Las flechas punteadas son las aristas condicionales, con la etiqueta que devuelve la función de ruteo (`despues_del_estratega` y `despues_del_revisor`):
- **"fuera de alcance o sin canal"** (estratega → end): el flujo termina sin llamar al redactor ni al revisor, y la app le explica al usuario por qué.
  - **Fuera de alcance:** el pedido no es una pieza de comunicación para clientes de Hornero (post, email, WhatsApp, push o LinkedIn). Por ejemplo, "¿Quién va a ganar el Mundial?", "¿cuánto vendimos en marzo?" o "redactá un mail para un proveedor". El estratega lo decide antes de usar ninguna tool y la app responde: *"Solo puedo ayudarte a crear piezas de comunicación para clientes de Hornero…"*.
  - **Sin canal:** el pedido sí es de Marketing, pero el canal no es ninguno de los que hay en el historial (por ejemplo, "un aviso para la radio"). La app pide elegir uno de los canales disponibles.
- **"pedido de Marketing"** (estratega → redactor): sigue el flujo.
- **"rechazada: corregir"** (revisor → redactor): la pieza se rechazó y quedan borradores. Los controles por código corren **dentro** del nodo revisor, antes de llamar al LLM, así que esta misma flecha cubre los dos rechazos: si falla un control, la pieza vuelve al redactor sin llamar al revisor LLM; si los controles pasan y el revisor la rechaza, también vuelve.
- **"aprobada o sin más borradores"** (revisor → guardar): la pieza se aprobó o ya se usaron los 3 borradores; guardar solo agrega al CSV las aprobadas.

### 1.2 Diagrama completo de la etapa 1

El mismo flujo, con los datos que recibe cada paso y los controles por código:

<img src="etapa1/diagrama_completo_etapa1.png" alt="Diagrama completo de la etapa 1: agentes, controles por código, datos y referencias" width="700">

<details>
<summary>Código Mermaid del diagrama</summary>

```mermaid
flowchart TD
    P(["fa:fa-users Pedido en lenguaje natural"]) --> E[Estratega]
    E -- "fuera de alcance o sin canal" --> F1(["fa:fa-users Fin: se informa al usuario"])
    E -- brief --> R[Redactor]
    R -- borrador --> C{Controles por código}
    C -- "falla: observaciones" --> R
    C -- pasan --> V[Revisor]
    V -- "NO APROBADA y menos de 3 borradores: observaciones" --> R
    V -- "APROBADA o 3 borradores" --> G[Guardar]
    G --> F2(["fa:fa-users Respuesta y pasos en la app"])

    PDF[(guia_de_marca.pdf)] -- "chunks por sección + embeddings" --> IDX[(Índice FAISS)]
    P -. "el pedido tal cual" .-> EMB[Embedder]
    EMB -- "vector del pedido: búsqueda por similitud" --> IDX
    CSV[(contenidos_aprobados.csv)]

    IDX -. "① RAG con el pedido" .-> E
    IDX -. "② RAG" .-> R
    IDX -. "③ fila del canal" .-> R
    IDX -. "④ RAG + fila del canal" .-> V
    IDX -. "⑤ límites del canal" .-> C
    CSV -. "⑥ leer_historial" .-> E
    CSV -. "⑦ ejemplos del canal" .-> R
    CSV -. "⑧ similitud + frases (copia)" .-> C
    G -- "⑨ guardar_pieza" --> CSV

    subgraph REF["Referencias"]
        direction TB
        L1[Agente LLM]
        L2[Paso de código]
        L3[(Datos)]
        L0(["fa:fa-users Usuario"])
        L4["①②④ búsqueda por similitud en el índice"]
        L5["③④⑤ lectura directa del texto indexado"]
        L6["⑥⑦⑧ lectura del historial · ⑨ escritura"]
    end

    classDef agente fill:#dbeafe,stroke:#1e40af,color:#111;
    classDef codigo fill:#fef3c7,stroke:#b45309,color:#111;
    classDef datos fill:#dcfce7,stroke:#166534,color:#111;
    classDef borde fill:#e5e7eb,stroke:#374151,color:#111;
    classDef ref fill:#ffffff,stroke:#9ca3af,color:#111;
    class E,R,V,L1 agente;
    class C,G,EMB,L2 codigo;
    class PDF,IDX,CSV,L3 datos;
    class P,F1,F2,L0 borde;
    class L4,L5,L6 ref;
```

</details>

**Cada paso del flujo**

- **Índice de la guía (RAG, código).** Lee `guia_de_marca.pdf` con pdfplumber, convierte el texto en un string y las tablas a texto fila por fila, y lo parte en un chunk por sección numerada (11 chunks), detectando los títulos con una expresión regular; con chunks de tamaño fijo las reglas quedaban cortadas a la mitad, y así cada búsqueda trae la sección completa. Usa el modelo de embeddings `paraphrase-multilingual-MiniLM-L12-v2` y un índice FAISS con similitud coseno, guardado en `etapa1/indices/`. El mismo modelo es el **Embedder** del diagrama: en cada consulta convierte en vector lo que se busca, y FAISS devuelve las secciones más parecidas. Antes de usarlo verifica si ya está creado: si existe, lo levanta del disco, y solo lo rearma si no existe o si cambió el PDF; así no se vuelve a leer el PDF ni a calcular los embeddings en cada consulta, que es lo más lento.
- **Estratega (LLM `openai/gpt-oss-20b` en Groq).** Recibe el pedido, la lista de canales de Hornero y las secciones de la guía que trae el RAG ①. El pedido, es decir el requerimiento que escribe el usuario en la app, pasa tal cual por el embedder y FAISS devuelve la sección de la guía que más se le parece. Por ejemplo, si el usuario pide un email para recuperar clientes que tuvieron problemas con una entrega, trae la sección 8, "Recuperación de detractores". Además, el código hace siempre dos búsquedas fijas en el mismo índice, una de segmentos y otra de voz y tono, para que el estratega pueda elegir el tono. También consulta con la tool `leer_historial` ⑥ lo que el segmento ya recibió. Una vez recibido todo esto, tiene dos opciones: devolver el brief o cortar el flujo. El **brief** es el documento interno para el redactor, con canal, segmento, situación, objetivo, datos del pedido, lo ya comunicado, ángulo y tono; si agrega un beneficio que el pedido no trae, el código le pide rehacerlo. El flujo se **corta** si el pedido está fuera de alcance (no es una pieza para clientes de Hornero) o si el canal no existe en el historial, y la app le explica al usuario por qué.
- **Redactor (LLM `openai/gpt-oss-20b`).** Recibe el brief sin el campo "ya comunicado" (lo que el segmento ya recibió, para que no copie mensajes anteriores), las secciones de la guía que trae el RAG ② (voz y tono, reglas del canal, segmento, palabras prohibidas, legales, plazos y, si es recuperación, la sección 8), la fila de su canal ③ y ejemplos del canal que el segmento no recibió ⑦; en la corrección recibe además las observaciones. Si su canal tiene largo máximo, el prompt le pide apuntar al 80% (en WhatsApp, unos 250 de 300 caracteres): el LLM no cuenta caracteres con exactitud, y si apunta al máximo suele pasarse. Lo sumamos porque en una evaluación un WhatsApp quedó en 315 caracteres en los dos borradores y no se aprobó; el control por código sigue rechazando cualquier pieza de más de 300. Devuelve la pieza con tres campos: título interno, texto tal como se publica y una línea de imagen sugerida. No tiene tools ni control previo: el código ya le armó la entrada con lo justo.
- **Controles por código (antes del revisor).** Reciben el texto de la pieza, el pedido y el canal, y comparan contra los límites del canal ⑤ y el historial ⑧. Rechazan la pieza si tiene datos, beneficios, vigencias, contactos, links o características que el pedido no trae, tuteo, términos internos del brief, más caracteres, emojis o hashtags de los que permite el canal, o si es una copia del historial: similitud de 0.85 o más con una pieza **y** frases de 5 palabras iguales que no vienen del pedido ni de la guía (desde 0.97 es copia igual). Si alguno falla, la pieza vuelve al redactor con la falla como observación y **no se llama al revisor LLM**.
- **Revisor de marca (LLM `openai/gpt-oss-20b`).** Recibe por RAG ④ las secciones de la guía que controla su checklist (voz y tono, palabras prohibidas, legales, plazos, el segmento y, si es recuperación, la sección 8), la fila de su canal, el pedido original, la pieza y el resultado de los controles por código; no ve el historial ni el brief. Devuelve el checklist de la guía punto por punto (7 puntos más "datos inventados") y un veredicto. El código solo la aprueba si el veredicto es exactamente `APROBADA`, ningún punto es NO CUMPLE y no falta ninguno. La única excepción es el voseo: si lo marca NO CUMPLE pero el código no encuentra formas de tú ni de usted en la pieza, esa marca no cuenta. Si no se aprueba, vuelve al redactor mientras queden borradores.
- **Guardar (código).** Recibe la pieza aprobada y llama a la tool `guardar_pieza` ⑨, que la agrega como fila nueva de `contenidos_aprobados.csv` con fecha, canal, segmento, título y texto. Antes valida canal y segmento, y no guarda piezas vacías ni repetidas. La app muestra la pieza, la imagen sugerida y el detalle de cada paso con el tiempo, las llamadas y los tokens.

**Por qué el redactor recibe la fila de su canal directo del índice ③.** La sección "Reglas por canal" de la guía es una tabla, y la búsqueda por similitud no siempre la traía: con "reglas por canal WhatsApp" no llegaba para WhatsApp, Push ni Email. El redactor necesita los límites exactos de su canal desde el primer borrador (largo, emojis, hashtags, llamado a la acción), así que el código lee esa fila del texto ya indexado, sin buscar. Es la misma fila que usan los controles por código, así que el redactor escribe con los mismos límites con los que después se controla la pieza.

**Por qué hay controles por código antes del revisor LLM.** El revisor tenía las reglas de la guía en su system prompt, pero al leer las piezas que aprobaba vimos que no siempre las aplicaba (aprobó un push que decía "Abre la app" en vez de "Abrí la app"; un post que describía los muebles con "materiales resistentes", algo que el pedido no decía; un email con un teléfono 0800-123-456 y un mail de soporte que no existen, y un WhatsApp con un link a `hornero.com` en vez de `hornero.com.ar`). Es decir, aprobaba piezas con tuteo, con datos que nadie le había dado o con links que no son los de Hornero. Por eso lo que se puede verificar con exactitud lo controla el código, que no depende de que el LLM obedezca: si la pieza tiene uno de esos errores, se rechaza aunque el revisor la apruebe. Al sumar los controles, la aprobación bajó de 10/12 a 5/12 porque esos errores empezaron a detectarse, y después de ajustar qué recibe cada agente (las reglas de su canal desde el primer borrador, notas propias de cada canal, que el revisor aplique solo las de su canal y acepte los marcadores, y búsquedas del RAG que traigan las secciones correctas) volvió a 12/12, esta vez sin esos errores. Como el control corre antes que el revisor, cuando falla no se lo llama, y se ahorra una llamada al LLM con su entrada completa (secciones de la guía, pieza y medidas).

**Por qué los marcadores `[X%]`, `[DD/MM]`, `[CONTACTO]`, `[LINK]` y `[ACCIÓN DE MEJORA]`.** La regla es simple: si falta un dato, el LLM no lo inventa y deja un marcador entre corchetes para que lo complete una persona de Marketing antes de publicar. Hace falta porque la guía pide datos que el pedido casi nunca trae (el porcentaje y la vigencia de una promoción, un canal de contacto, o qué se está haciendo para mejorar en una recuperación de clientes), y sin marcadores el redactor los inventaba ("un transportista dedicado", "ya lo solucionamos", un 0800). Con los marcadores la pieza queda completa y con el formato de la guía, y los controles por código aceptan el marcador pero rechazan un valor inventado.

## 2. Agentes, tools y datos de cada uno, y por qué

| Agente | Qué recibe | Tools y datos | Qué hace | Ejemplo (consulta 3) |
|---|---|---|---|---|
| **Estratega** | El pedido | `leer_historial(segmento)` y RAG de la guía con el pedido (más segmentos y voz y tono) | Decide si el pedido es de Marketing, el canal y el segmento. Arma un brief con objetivo, ángulo, datos del pedido y lo ya comunicado al segmento. | Pedido: WhatsApp para Nuevos con 15% en Cocina → brief: WhatsApp, Nuevos, "15% en Cocina" |
| **Redactor** | El brief sin "ya comunicado" (para que no copie mensajes anteriores), la fila de su canal en la guía, el RAG de la guía y ejemplos del canal | Ninguna tool: el código le pasa todo | Escribe la pieza y, en los borradores siguientes, corrige según las observaciones. | *"Hola, {nombre}. ¿Querés renovar tu cocina? Con el 15% de descuento… 👉 [LINK]"* |
| **Revisor** | Solo la pieza, el pedido, la fila de su canal y las secciones de la guía que controla su checklist (RAG) | Ninguna tool | Responde punto por punto el checklist de la guía (sección 10) más "datos inventados", y da el veredicto. | Checklist (tono, largo del canal, legales, palabras prohibidas, datos inventados…) → `APROBADA` |
| **Guardar** (código) | La pieza aprobada | `guardar_pieza` | Agrega una fila a `contenidos_aprobados.csv` (fecha, canal, segmento, título, texto). | Fila nueva:<br>• **fecha:** día y hora del guardado (`AAAA-MM-DD HH:MM`)<br>• **canal:** WhatsApp<br>• **segmento:** Nuevos<br>• **titulo:** Promo Cocina 15%<br>• **texto:** la pieza completa |

**Por qué estos agentes, tools y datos.**
- **Tres agentes, como el proceso manual de Marketing:** uno define qué comunicar, otro lo escribe y otro revisa. Separar quién escribe de quién revisa es lo que evita que la pieza se apruebe a sí misma.
- **Solo el estratega tiene una tool (`leer_historial`):** es el que decide el ángulo, y para eso necesita saber qué recibió el segmento. El redactor y el revisor no tienen tools: el código les arma la entrada con lo justo, y así no dependen de que un modelo chico (`gpt-oss-20b`) llame bien a una tool.
- **`guardar_pieza` la llama el código del nodo `guardar`, no un agente:** así solo se guarda una pieza aprobada por el revisor y por los controles.
- **El código decide qué recibe cada agente:**
  - El revisor no ve el historial: solo necesita la pieza para juzgarla.
  - El redactor no ve lo "ya comunicado". Cuando lo veía, lo citaba o lo copiaba.
  - El redactor recibe como ejemplo solo piezas del canal que **ese segmento no recibió**, y sin promociones ajenas al pedido. Si no queda ninguna, recibe solo el esqueleto del formato.


**RAG.**

1. **Armado del índice** (archivo fuente: `rag.py`). Lee `guia_de_marca.pdf` con pdfplumber (las tablas, fila por fila) y lo parte en un chunk por sección numerada (11 chunks). Calcula los embeddings con `paraphrase-multilingual-MiniLM-L12-v2` y los indexa en FAISS con similitud coseno. El índice se guarda en `indices/` y en las siguientes ejecuciones se levanta de ahí; solo se rearma si no existe, si el PDF es más nuevo o si cambió la forma de partir el texto.
2. **Búsqueda** (se llama desde `tools.py`). `buscar_en_guia(consultas)` trae, por cada búsqueda, la sección más parecida, sin repetir; `guia_completa()` devuelve todas las secciones en orden.
3. **Qué busca cada agente** (lo decide `agentes.py`):
   - **Estratega:** el pedido tal cual (pasa por el embedder), más dos búsquedas fijas: segmentos, y voz y tono.
   - **Redactor:** búsquedas armadas por el código con su canal y su segmento (voz y tono, reglas del canal, segmento, palabras prohibidas, legales, plazos y, si es recuperación, la sección 8).
   - **Revisor:** las secciones que controla su checklist, la de su segmento y, si es recuperación, la sección 8.
   - **Controles por código:** la guía completa, porque necesitan la tabla de canales entera y los valores permitidos.

**Modelo:** `openai/gpt-oss-20b` en Groq, con `temperature=0`.

## 3. Entrenamiento, validación e interpretación de los modelos

No aplica a la etapa 1: Marketing no usa modelos de machine learning. Los dos modelos van en la etapa 2.

## 4. Decisiones de diseño y alternativas descartadas

**Controles por código antes del revisor.** Al leer las piezas aprobadas encontramos que el revisor tenía las reglas de la guía en el prompt pero no las aplicaba. Aprobaba "Abre la app" (tuteo), materiales inventados, un 0800 inventado y `hornero.com` en vez de `hornero.com.ar`. Por eso lo verificable se controla con código, y la pieza se rechaza aunque el revisor la apruebe:

| Control | Qué rechaza |
|---|---|
| Datos inventados | %, $, fechas, cuotas, beneficios, vigencias, contactos, links y características del producto que el pedido no trae |
| Reglas del canal | Largo, emojis y hashtags, leídos de la tabla "Reglas por canal" de la guía (no escritos a mano) |
| Tono | Tuteo ("Descubre", "tienes", "para ti") en vez de voseo, y términos internos del brief ("voseo", "brief") |
| Copia | Similitud coseno ≥ 0.85 con una pieza del historial (mismos embeddings del RAG) y frases de 5 palabras iguales que no vienen del pedido ni de la guía; desde 0.97, copia igual. Los embeddings miden el tema: dos piezas distintas sobre lo mismo dan ~0.90 sin compartir una oración |

- Cuando el pedido no trae un dato, la pieza usa un **marcador** para que lo complete Marketing: `[X%]`, `[DD/MM]`, `[CONTACTO]`, `[LINK]`, `[ACCIÓN DE MEJORA]`. Así se cumple "no inventar datos" sin dejar la pieza incompleta.
- Si un control falla, **no se llama al revisor**: el redactor corrige eso primero, y se ahorran llamadas y tokens.
- Las listas son cortas y sin palabras ambiguas, porque un falso positivo cuesta un borrador.

**Ciclo de corrección (hasta 3 borradores).** Las observaciones del revisor o de los controles vuelven al redactor, que corrige hasta dos veces. Con 2 borradores, una corrección que arreglaba la copia pero metía otra falla ya no tenía vuelta. Cada vuelta suma 1 o 2 llamadas al LLM, así que el tope también limita el tiempo y los tokens.

**Revisor estricto.**
- Aprueba solo si el veredicto es exactamente `APROBADA`, ningún punto del checklist es NO CUMPLE y no falta ninguno.
- Aplica solo las reglas de su canal: antes rechazaba un push por no llevar #HorneroEnCasa, que es de Instagram.

**Reglas por canal en la entrada del redactor, no en el prompt general.** Cuando todas las aclaraciones estaban en el prompt, el email copiaba el link de legales de WhatsApp, y el WhatsApp cerraba con "Abrí la app", que es del push. En WhatsApp la nota también le pide apuntar a unos 250 caracteres: los 300 de la guía incluyen el link y los legales, y una pieza de 315 se quedó sin aprobar.

**Recuperación de clientes (sección 8 de la guía).** La guía pide reconocer el problema, contar qué se hace para mejorar, ofrecer un beneficio y dar un contacto. El pedido no trae ni la acción de mejora ni el contacto, y el redactor los inventaba ("un transportista dedicado", "ya lo solucionamos"). Ahora esos dos datos van como marcadores, el cupón va en el cuerpo y la pieza no supone el estado del pedido. Además, la guía recomienda la frase "Sabemos que tu experiencia no fue la que esperabas", que ya usa el email de recuperación del historial: seguirla al pie de la letra dejaba la pieza al borde del control de copia (similitud 0.85, 2/3 en la evaluación). El redactor ahora escribe un asunto directo ("Tu pedido tuvo un problema") y la similitud bajó a 0.81 (3/3).

**Guardado.** Se guarda toda pieza aprobada, porque el entregable pide las piezas de todas las consultas de prueba, y solo la consulta 3 dice "guardalo". Si el pedido dice explícitamente que no se guarde, se respeta.


**Alternativas descartadas:**
- **Un solo agente con toda la guía:** no separa quién escribe de quién revisa, que es justamente lo que el proceso manual hace bien.
- **Confiar solo en el revisor LLM:** aprobaba 10/12, pero con errores de la guía.
- **Un control por código para cada error observado:** se frenó cuando `agentes.py` pasó las mil líneas. Más listas ajustadas a 4 consultas arriesgan rechazar de más con otros pedidos; lo que quedó se resolvió por prompt o con marcadores.
- **Subir el umbral de copia** para que pasara el email de recuperación: dejaría pasar copias reales. Se resolvió desde el prompt (ver "Recuperación de clientes").

**Alternativas que probamos en el RAG:**

| Alternativa | Qué pasó | Qué quedó |
|---|---|---|
| Chunks de tamaño fijo (600 caracteres con solapamiento) | Cortaban las reglas por la mitad | Un chunk por sección; el tamaño fijo queda solo para una sección muy larga |
| Armar el índice en cada consulta | Releer el PDF y calcular los embeddings es lo más lento del sistema | Índice guardado en disco |
| Pedido tal cual en el redactor | La consulta 1 bajó de 3/3 a 0/3: traía secciones que no correspondían (en el push de aires, la de recuperación) | Pedido solo en el estratega; el redactor usa búsquedas del código |
| Guía completa para el revisor | Funcionaba, pero recibía las 11 secciones aunque su checklist usa unas 6 | RAG con las secciones del checklist; la evaluación final dio 12/12 |

## 5. Límites de alcance

Los límites están en dos capas: el **prompt** le dice a cada agente qué puede hacer, y el **código** verifica lo que se puede verificar, sin depender de que el LLM obedezca.

**1. Qué pedidos acepta el sistema.** Solo piezas de comunicación para clientes de Hornero: posts de Instagram o LinkedIn, emails, WhatsApp y push.
- El prompt del estratega le pide decidir el alcance **antes** de usar cualquier tool y responder solo `FUERA DE ALCANCE` si el pedido es otra cosa.
- El código busca esa respuesta y corta el flujo: no se llama al redactor, ni al revisor, ni se guarda nada. La app responde *"Solo puedo ayudarte a crear piezas de comunicación para clientes de Hornero…"*.
- Ejemplo: "¿Quién va a ganar el Mundial?" termina en el estratega.

**2. Canal y segmento válidos.** El código lleva el canal del brief al nombre exacto del historial ("Instagram (post)" → "Instagram"). Si no es ninguno de los canales del historial, el flujo termina y la app pide elegir uno. El segmento se limita a Nuevos, Recurrentes, Premium o Todos.

**3. No inventar datos.**
- Todos los prompts que escriben (estratega y redactor) incluyen la regla explícita de no inventar precios, plazos de entrega, códigos de descuento, contactos ni características del producto. El revisor tiene "datos inventados" como un punto más de su checklist.
- Lo que el pedido no trae va como **marcador** para que lo complete Marketing: `[X%]`, `[DD/MM]`, `[CONTACTO]`, `[LINK]`, `[ACCIÓN DE MEJORA]`.
- Los **controles por código** rechazan la pieza si aparece un %, un precio, una fecha, un beneficio, un contacto o un link que el pedido no trae, aunque el revisor la apruebe.
- Si el brief agrega un beneficio que el pedido no menciona (por ejemplo, cuotas tomadas de una pieza vieja del historial), el código le pide al estratega que lo rehaga.

**4. Cada agente ve y hace solo lo que necesita.**
- Solo el estratega tiene una tool (`leer_historial`), y es de lectura.
- El redactor no tiene tools y no ve lo ya comunicado al segmento.
- El revisor no tiene tools y no ve el historial ni el brief: solo la pieza, el pedido y las secciones de la guía que aplican.

**5. Qué se guarda.** Ningún agente escribe en el historial: `guardar_pieza` la llama el código, y solo con piezas aprobadas. La tool además valida el canal y el segmento, no guarda piezas vacías ni repetidas, y usa las mismas columnas del CSV. Si el pedido dice explícitamente que no se guarde, se respeta.

**6. Cuánto puede iterar.** Como máximo 3 borradores (`MAX_BORRADORES`): el flujo no puede quedar corrigiendo indefinidamente ni gastar tokens sin tope.

**7. Errores.** Si algo falla (por ejemplo, Groq no responde), `responder` atrapa el error y la app muestra un mensaje en vez de romperse.

## 6. Tiempos de respuesta

La tabla de tiempos que pide Hornero es de la etapa 2. Para la etapa 1 medimos tiempo, llamadas al LLM y tokens de cada consulta de prueba: un pedido tarda entre 32 y 60 s en promedio y usa unos 12.000 tokens. El detalle y las conclusiones están en el **Anexo A**.

## 7. Extra A2A

No aplica a la etapa 1: el extra conecta el orquestador de la etapa 2 con uno de sus especialistas por A2A.

## 8. Limitaciones conocidas

**Calidad de las piezas**
- **El revisor LLM aprueba errores que el código no puede detectar.** Por ejemplo, productos y medios de pago inventados en WhatsApp ("estufas", "pagá con tu tarjeta") o "Enhorabuena" en un email, que no es español rioplatense.
- **Los controles por código son listas escritas a mano** (formas de tuteo, beneficios, características): detectan las formas comunes, no todas. Agregar más palabras aumenta el riesgo de rechazar piezas correctas.
- **El control de links mira el dominio, no la ruta:** un WhatsApp aprobado inventó `hornero.com.ar/cocina15` en vez de usar `[LINK]`.
- **Aprobada no garantiza bien escrita:** hay que leer las piezas, y las que tienen marcadores (`[X%]`, `[CONTACTO]`) no se pueden publicar hasta que Marketing los complete.

**Alcance**
- **La decisión de alcance la toma un LLM.** Un pedido ambiguo (por ejemplo, un mail interno o a un proveedor) podría clasificarse mal. Lo probamos con un caso claramente fuera de alcance, no con casos límite.
- **El estratega ve por defecto las últimas 8 piezas del segmento** (`leer_historial(segmento, cantidad=8)`): hoy alcanza para el historial completo de cada segmento, pero si el historial crece se dejan afuera las más viejas y una de ellas podría repetirse.

**Infraestructura**
- **Límite diario de Groq:** 200.000 tokens por organización (todas las keys de una misma cuenta comparten el límite), unos 16 pedidos por día (unos 12.000 tokens cada uno).
- **Tiempo variable:** de 17 a 69 s, sobre todo por la espera cuando se llega al límite de tokens por minuto de la cuenta gratuita.
- **Un solo usuario a la vez:** el contador de uso es uno por proceso y el CSV se escribe sin bloqueo, así que dos pedidos simultáneos mezclarían los números y podrían pisar una fila.

## Anexo A: evaluación de la etapa 1 (`evaluar.py`)

### Qué es y para qué se hizo

`evaluar.py` es un script que corre el sistema completo con las 4 consultas de prueba de Hornero y mide cómo le va. Lo hicimos por dos motivos:

- **Un LLM no responde siempre igual.** El mismo pedido puede salir aprobado en una corrida y rechazado en la siguiente, así que probar una vez no alcanza. La función `medir()` repite cada consulta varias veces y cuenta en cuántas funciona.
- **Necesitábamos comparar versiones del código.** Cada cambio (un control nuevo, un prompt distinto, otra búsqueda en el RAG) se validó corriendo la evaluación antes y después.

### Cómo se midió

- Cada consulta se corrió **3 veces** con la versión final del código. La consulta 2 se volvió a correr después del último ajuste, que solo cambia las piezas de recuperación.
- De cada corrida se anota: si la pieza quedó aprobada, cuántos borradores hicieron falta, cuántas llamadas al LLM y tokens usó, y cuántos segundos tardó.
- Se guarda también **el texto de cada pieza y las observaciones del revisor** en `etapa1/evaluacion_etapa1.csv`, para poder leerlas.
- Después de cada corrida se restaura `contenidos_aprobados.csv`, así todas parten del mismo historial (las 8 filas originales) y una pieza guardada en una corrida no cambia la siguiente.
- El caso fuera de alcance ("¿Quién va a ganar el Mundial?") se corre con `python evaluar.py --consultas fuera`. Acá "funcionó" quiere decir que el sistema lo rechazó; con la versión final lo rechaza sin llamar al redactor ni al revisor.

### Resultados

> Medido con la versión anterior del código (`MAX_BORRADORES = 2` y control de copia solo por similitud ≥ 0.85). Después se pasó a 3 borradores, al control de copia por frases compartidas y al control del voseo por código, y la evaluación no se volvió a correr.

| Consulta | Aprobadas | Borradores (prom.) | Llamadas al LLM (prom.) | Tokens (prom.) | Segundos (prom. / máx.) |
|---|---|---|---|---|---|
| 1. Instagram, Premium, muebles de exterior | 3/3 | 1.7 | 5.0 | 11.892 | 45 / 55 |
| 2. Email, recuperación por entrega | 3/3 | 1.0 | 5.0 | 12.951 | 60 / 69 |
| 3. WhatsApp, Nuevos, 15% en Cocina | 3/3 | 1.3 | 4.3 | 9.877 | 32 / 40 |
| 4. Push, Recurrentes, aires sin repetir | 3/3 | 1.3 | 5.3 | 12.799 | 49 / 57 |

### Conclusiones

1. **El sistema es confiable con las consultas de prueba:** 12 de 12 corridas terminaron con una pieza aprobada.
2. **El ciclo de corrección hace falta, y una corrección alcanza.** 8 corridas se aprobaron al primer borrador y 4 necesitaron una corrección. Ninguna se quedó sin pieza con el tope de 2 borradores. El post de Instagram fue el que más correcciones necesitó (2 de 3 corridas).
3. **El costo es bajo y predecible:** entre 4 y 6 llamadas al LLM y unos 12.000 tokens por pedido. Cada corrección suma alrededor de 1 llamada y 3.000 tokens.
4. **El tiempo depende sobre todo del límite de Groq, no del sistema.** Las corridas fueron de 17 a 69 s, pero corridas iguales (consulta 2: 1 borrador, 5 llamadas y casi los mismos tokens) tardaron de 43 a 69 s. La diferencia es la espera del cliente de Groq cuando se llega al límite de tokens por minuto de la cuenta gratuita.
5. **"Aprobada" no es lo mismo que "bien escrita".** La primera versión aprobaba 10 de 12 piezas, pero al leerlas varias tenían errores de la guía (tuteo, datos inventados, un dominio equivocado). Al sumar los controles por código la tasa bajó a 5 de 12, porque ahora esos errores se rechazaban. Ajustando los prompts, las reglas por canal y las búsquedas del RAG llegó a 12 de 12. Por eso la evaluación guarda el texto de cada pieza: la tasa de aprobación sola no alcanza para saber si el sistema anda bien.
6. **La evaluación también encuentra problemas de la guía.** El email de recuperación dio 2/3: la guía recomienda una frase que ya usa el email del historial, y seguirla dejaba la pieza al borde del control de copia. Con un asunto directo pasó a 3/3.

## Anexo B: archivos de la etapa 1

### B.1 Qué hay en `etapa1/`

| Archivo | Qué hace |
|---|---|
| `main.py` | App de Streamlit. Solo conoce `responder(pregunta)`, el contrato que pidió Hornero. |
| `agentes.py` | Los tres agentes, sus system prompts, los controles por código, el `StateGraph` y `responder`. |
| `tools.py` | Las dos tools del historial (`leer_historial`, `guardar_pieza`) y las funciones de datos que usa el código (guía, ejemplos del canal, similitud). |
| `rag.py` | El RAG de la guía: lee el PDF, lo parte por sección, calcula los embeddings y guarda o levanta el índice FAISS. |
| `evaluar.py` | Corre las consultas de prueba varias veces y guarda cada corrida en `evaluacion_etapa1.csv` (Anexo A). |
| `evaluacion_etapa1.csv` | Resultado de la evaluación final: una fila por corrida, con la pieza y las observaciones. |
| `datos/etapa1/` | `guia_de_marca.pdf` y `contenidos_aprobados.csv` (las 8 filas originales más una pieza por consulta de prueba). |
| `indices/` | El índice FAISS de la guía: `guia_marca.faiss` (vectores) y `guia_marca_chunks.json` (textos). |
| `grafo_etapa1.png`, `diagrama_completo_etapa1.png` | Las imágenes del punto 1. |
| `CLAUDE.md` | Contexto del proyecto para quien siga trabajando en la carpeta: arquitectura, reglas y cuidados al cambiar cosas. |
| `requirements.txt`, `ejemplo_mcp.py` | Dependencias y el ejemplo de MCP de la plantilla (la etapa 1 no usa MCP). |

### B.2 `main.py`: la app

```mermaid
flowchart TD
    U(["El usuario escribe un pedido en el chat"]) --> IN["st.chat_input"]
    IN --> RESP["responder(pregunta)<br/>en agentes.py"]
    RESP --> OUT1["Muestra la respuesta:<br/>la pieza aprobada o el motivo del rechazo"]
    RESP --> OUT2["Expander 'Ver detalle':<br/>un bloque por paso del grafo<br/>+ ⏱ tiempo, llamadas y tokens"]
    OUT1 --> H[("st.session_state.historial<br/>guarda la conversación")]
    OUT2 --> H
    H -. "se vuelve a dibujar en cada interacción" .-> U

    classDef ui fill:#e5e7eb,stroke:#374151,color:#111;
    classDef llamada fill:#dbeafe,stroke:#1e40af,color:#111;
    class U,IN,OUT1,OUT2,H ui;
    class RESP llamada;
```

### B.3 `agentes.py`: los agentes, los controles y el grafo

```mermaid
flowchart TD
    RESP["responder(pregunta)<br/>contrato con main.py"] --> EJ["ejecutar_marketing(pedido)<br/>reinicia ContadorUso y mide el tiempo"]
    EJ --> PG["pide_guardar(pedido)<br/>¿dice 'guardalo' o 'no lo guardes'?"]
    EJ --> INV["flujo_marketing.invoke<br/>el StateGraph compilado"]

    subgraph GRAFO["StateGraph(EstadoMarketing)"]
        NE["nodo_estratega"] --> NR["nodo_redactor"]
        NR --> NV["nodo_revisor"]
        NV -- "rechazada y menos de 3 borradores" --> NR
        NV -- "aprobada o 3 borradores" --> NG["nodo_guardar"]
    end
    INV --> NE

    NE -. "usa" .-> AE["agente_estratega<br/>create_agent + leer_historial"]
    NE -. "controla el brief" .-> BB["beneficios_del_brief<br/>si trae beneficios no pedidos, se rehace"]
    NR -. "filtra el brief" .-> BR["brief_para_redactor<br/>saca lo ya comunicado"]
    NR -. "usa" .-> AR["agente_redactor<br/>create_agent, sin tools"]
    NV -. "primero" .-> CC["controles_de_codigo<br/>valores, beneficios, vigencias, tuteo,<br/>largo, contactos, características, copia"]
    NV -. "si pasan" .-> AV["agente_revisor<br/>create_agent, sin tools"]
    NV -. "lee" .-> LR["leer_revision<br/>checklist de 8 puntos + veredicto"]
    NG -. "llama" .-> GP["guardar_pieza<br/>tools.py"]

    INV --> FR["formatear_respuesta<br/>+ uso: llamadas, tokens, segundos"]
    FR --> RESP

    CONF["Configuración: llm Groq gpt-oss-20b, temperature 0<br/>MAX_BORRADORES = 3 · GUARDAR_SIEMPRE = True<br/>ContadorUso: callback que cuenta llamadas y tokens"]
    PROMPTS["System prompts: SYSTEM_ESTRATEGA, SYSTEM_REDACTOR, SYSTEM_REVISOR<br/>REGLA_NO_INVENTAR · NOTA_RECUPERACION · NOTAS_DEL_CANAL"]
    CONF -.-> AE & AR & AV
    PROMPTS -.-> AE & AR & AV

    classDef entrada fill:#e5e7eb,stroke:#374151,color:#111;
    classDef nodo fill:#ede9fe,stroke:#5b21b6,color:#111;
    classDef agente fill:#dbeafe,stroke:#1e40af,color:#111;
    classDef codigo fill:#fef3c7,stroke:#b45309,color:#111;
    class RESP,EJ,INV,FR,PG entrada;
    class NE,NR,NV,NG nodo;
    class AE,AR,AV agente;
    class CC,LR,BB,BR,GP,CONF,PROMPTS codigo;
```

### B.4 `tools.py` y `rag.py`: el acceso a los datos

`rag.py` arma el índice de la guía; `tools.py` expone la guía y el historial a los agentes y a los controles. En azul, las dos tools (`@tool`) del historial; en amarillo, funciones que usa el código del grafo y no el LLM.

```mermaid
flowchart TD
    PDF[("datos/etapa1/guia_de_marca.pdf")]
    CSV[("datos/etapa1/contenidos_aprobados.csv")]

    subgraph RAG["rag.py · IndiceRAG"]
        EX{"¿existe indices/guia_marca.faiss<br/>con la misma versión de chunking?"}
        EX -- "sí" --> LOAD["faiss.read_index<br/>+ guia_marca_chunks.json"]
        EX -- "no" --> LEER["leer_pdf<br/>texto y tablas, sin pies de página"]
        LEER --> DIV["dividir_por_secciones<br/>un chunk por sección numerada"]
        DIV --> EMB["embeddings<br/>paraphrase-multilingual-MiniLM-L12-v2"]
        EMB --> SAVE["faiss.write_index + json.dump<br/>en indices/"]
    end
    PDF --> EX

    LOAD & SAVE --> BG["buscar_en_guia(consultas)<br/>los chunks más parecidos"]
    LOAD & SAVE --> GC["guia_completa()<br/>todos los chunks del índice, en orden"]

    CSV --> LH["@tool leer_historial(segmento)<br/>lo que recibió el segmento"]
    CSV --> EJ["ejemplos_de_canal<br/>piezas del canal que el segmento no recibió,<br/>o solo el esqueleto"]
    CSV --> PMP["pieza_mas_parecida<br/>similitud coseno con el historial"]
    CSV --> AUX["rotulos_del_canal · dominios_del_historial<br/>normalizar_canal"]
    GP["@tool guardar_pieza<br/>valida canal y segmento, evita duplicados,<br/>limpia espacios y agrega la fila"] --> CSV

    BG --> USO1["Estratega (con el pedido),<br/>Redactor y Revisor"]
    GC --> USO2["Controles y fila del canal<br/>límites, valores permitidos"]
    LH --> USO3["Estratega, como tool"]
    EJ --> USO4["Redactor"]
    PMP --> USO5["Controles: copia"]
    AUX --> USO6["Redactor y controles: formato,<br/>links permitidos, canal"]
    USO7["nodo_guardar"] --> GP

    classDef datos fill:#dcfce7,stroke:#166534,color:#111;
    classDef tool fill:#dbeafe,stroke:#1e40af,color:#111;
    classDef func fill:#fef3c7,stroke:#b45309,color:#111;
    classDef uso fill:#e5e7eb,stroke:#374151,color:#111;
    class PDF,CSV datos;
    class LH,GP tool;
    class EX,LOAD,LEER,DIV,EMB,SAVE,BG,GC,EJ,PMP,AUX func;
    class USO1,USO2,USO3,USO4,USO5,USO6,USO7 uso;
```
