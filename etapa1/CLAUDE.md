# Etapa 1: Marketing de Hornero

Contexto para quien trabaje en esta carpeta (personas o asistentes de código como Claude Code).

## Qué es

TP de Aplicaciones de IA Generativa. Hornero es un e-commerce argentino de hogar y electro. La etapa 1
automatiza el proceso de Marketing: a partir de un pedido en lenguaje natural, el sistema arma una pieza
de comunicación (post de Instagram o LinkedIn, email, WhatsApp o push) que cumple la guía de marca, y
sugiere en una línea qué imagen podría acompañarla. Se evalúa solo el texto de la pieza.

La consigna completa está en `../Consigna_TP.pdf`. En el código y en los textos se habla de "lo que nos
pidió Hornero", no de "la consigna", y no se mencionan las clases.

## Archivos

| Archivo | Qué hace |
|---|---|
| `main.py` | App de Streamlit. Solo conoce `responder(pregunta)`: no tocarla salvo para agregar cosas a la interfaz. |
| `agentes.py` | Los tres agentes, los controles por código, el `StateGraph` y `responder`. |
| `tools.py` | Las dos `@tool` del historial (`leer_historial`, `guardar_pieza`) y funciones de datos que usa el código. |
| `rag.py` | RAG genérico sobre un PDF: pdfplumber, chunks por sección, embeddings y FAISS guardado en disco. |
| `evaluar.py` | Corre las consultas de prueba varias veces y guarda cada corrida en `evaluacion_etapa1.csv`. |
| `datos/etapa1/` | `guia_de_marca.pdf` y `contenidos_aprobados.csv` (el historial de piezas). |
| `indices/` | El índice FAISS de la guía (`guia_marca.faiss` + `guia_marca_chunks.json`). Está subido al repo. |
| `ejemplo_mcp.py` | Ejemplo de MCP de la plantilla; la etapa 1 no lo usa. |

## Cómo correrlo

```bash
cd etapa1
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# .env con GROQ_API_KEY=... (ver ../.env.example); nunca se sube al repo
streamlit run main.py
python evaluar.py                     # las 4 consultas de prueba, 3 corridas cada una
python evaluar.py --consultas 3       # una sola consulta
python evaluar.py --consultas fuera   # el caso fuera de alcance: "funcionó" = lo rechazó
```

## Arquitectura

Pipeline secuencial con `StateGraph` de LangGraph: estratega → redactor → revisor → guardar.

- **Estratega** (LLM + tool `leer_historial`): decide si el pedido está en alcance y arma el brief
  (canal, segmento, situación, objetivo, datos del pedido, ya comunicado, ángulo, tono). Recibe las
  secciones de la guía que trae el RAG buscando con el pedido tal cual (más dos búsquedas fijas de
  segmentos y tono). Si está fuera de alcance o el canal no existe, el flujo termina.
- **Redactor** (LLM, sin tools): escribe TITULO, TEXTO e IMAGEN SUGERIDA. El código le pasa el brief sin
  lo ya comunicado, las secciones de la guía que trae el RAG, la fila de su canal de la tabla de la guía
  y ejemplos del canal que el segmento no recibió. Si el canal tiene largo máximo, el prompt le pide
  apuntar al 80% (en WhatsApp, unos 250 de 300 caracteres).
- **Controles por código** (dentro de `nodo_revisor`, antes del LLM): datos inventados, beneficios,
  vigencias, contactos, links, características, tuteo, términos del brief, límites del canal y copia
  (similitud ≥ 0.85 con una pieza del historial **y** frases de 5 palabras compartidas que no vienen
  del pedido ni de la guía; desde 0.97 es copia igual). Si fallan, la pieza vuelve al redactor sin
  llamar al revisor; si es copia, le muestran la pieza vieja y las frases a reescribir.
- **Revisor** (LLM, sin tools): recibe por RAG las secciones de la guía que controla su checklist (voz y
  tono, palabras prohibidas, legales, plazos, el segmento y, si es recuperación, esa sección), la fila
  del canal, la pieza y los controles; devuelve el checklist
  de 8 puntos y el veredicto. Solo se aprueba si el veredicto es exactamente `APROBADA` y ningún punto
  falla o falta. Excepción: si marca NO CUMPLE en voseo y el código no encuentra formas de tú ni de
  usted en la pieza (`voseo_mal_rechazado`), esa marca no cuenta.
- **Guardar** (código): llama a `guardar_pieza` solo con piezas aprobadas.

Modelo: `openai/gpt-oss-20b` en Groq, `temperature=0`. Embeddings:
`paraphrase-multilingual-MiniLM-L12-v2`. `MAX_BORRADORES = 3` (1 borrador + 2 correcciones).

## Reglas que no hay que romper

- **Contrato con `main.py`:** `responder(pregunta)` devuelve `{"respuesta": str, "detalle": [{"titulo", "contenido"}]}`.
- **No inventar datos:** lo que el pedido no trae va como marcador para que lo complete Marketing:
  `[X%]`, `[DD/MM]`, `[CONTACTO]`, `[LINK]`, `[ACCIÓN DE MEJORA]`. Los controles aceptan el marcador y
  rechazan un valor inventado.
- **Español rioplatense con voseo** en las piezas ("abrí la app", "tenés"); el tuteo se rechaza.
- **El código decide qué recibe cada agente:** el revisor no ve el historial ni el brief; el redactor no
  ve lo ya comunicado.
- **`contenidos_aprobados.csv` es un entregable:** las 8 filas originales más una pieza por consulta de
  prueba. Mismas columnas: `fecha, canal, segmento, titulo, texto`.

## Cuidados al cambiar cosas

- `evaluacion_etapa1.csv` se midió con `MAX_BORRADORES = 2` y el control de copia anterior (solo
  similitud ≥ 0.85). No se volvió a correr con la versión actual.
- `evaluar.py` restaura `contenidos_aprobados.csv` después de cada corrida, pero **sobrescribe**
  `evaluacion_etapa1.csv` con las consultas que se corran. Si se corre una sola, guardar antes las otras.
- Si se cambia la forma de partir el PDF en `rag.py`, subir `VERSION_CHUNKING`: el índice se rearma
  solo (también si el PDF es más nuevo que el índice).
- El pedido tal cual pasa por el embedder solo en el estratega. El RAG del redactor usa búsquedas
  armadas por el código: se probó sumarle el pedido y la consulta 1 bajó de 3/3 a 0/3, porque trae
  secciones que no corresponden (en el push de aires, la de recuperación de clientes).
- El email de recuperación queda cerca del umbral de copia: la sección 8 de la guía fija la estructura y
  recomienda la frase "Sabemos que tu experiencia no fue la que esperabas", que ya usa el email del
  historial. `NOTA_RECUPERACION` pide un asunto directo, sin "Sabemos que", y la evaluación pasó de
  2/3 a 3/3 (similitud de 0.85 a 0.81). No subir el umbral: dejaría pasar copias reales. Las frases
  de la guía y del pedido no cuentan como copia (`pedido_y_guia`).
- Los controles por código siguen usando la guía completa (`guia_completa()`) para la tabla de canales
  y los valores permitidos; el RAG es solo lo que leen los LLM.
- Las etiquetas de las aristas condicionales del grafo son las claves que devuelven
  `despues_del_estratega` y `despues_del_revisor`; se ven en el dibujo del grafo.
- Groq gratuito: 200.000 tokens por día por organización, no por key (unos 16 pedidos) y límite por minuto; con
  `max_retries=5` el cliente espera y reintenta, por eso los tiempos varían.
