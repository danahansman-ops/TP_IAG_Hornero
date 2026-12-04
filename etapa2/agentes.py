"""
agentes.py: el orquestador de la etapa 2 y responder(), el único punto de entrada que usa main.py.

Patrón orchestrator-worker, en dos niveles:

    usuario ─► ORQUESTADOR ─┬─► consultar_marketing ─► pipeline de la etapa 1 (estratega → redactor → revisor → guardar)
                            ├─► consultar_rrhh      ─► especialista de RRHH   (RAG del manual, modelo de renuncias, SQL)
                            └─► consultar_supply    ─► especialista de Supply (modelo de ventas, MCP de clima, SQL)

- El orquestador no ve datos: sus únicas tools son las tres áreas. Decide a quién derivar, llama a las dos si la
  pregunta toca dos áreas y rechaza lo que no es de ninguna sin llamar a nada.
- Cada especialista tiene solo las tools de su área (especialistas.py) y Marketing es la etapa 1 sin cambios
  (marketing.py).
- Todos usan el mismo llm de marketing.py, con un solo ContadorUso: responder() informa las llamadas al LLM y los
  tokens de toda la consulta, incluidas las que hacen los especialistas y Marketing por dentro de una tool.

main.py solo usa responder(): devuelve {"respuesta": str, "detalle": [{"titulo", "contenido"}]}.
"""

import re
import time

import tools  # noqa: F401  (primero: carga LightGBM antes que torch, ver tools.py)
from langchain.agents import create_agent
from langchain_core.tools import tool

from especialistas import especialista_rrhh, especialista_supply, preguntar_especialista
from marketing import contador_uso, describir_uso, ejecutar_marketing, llm
from tools import PASOS, anotar


# Una cantidad suelta (377, 1.234, 17,6%, −4%), pero no una fecha como 07/12: lo que se borra del dato de otra
# área antes de pasárselo a Marketing (ver consultar_marketing)
CANTIDAD = re.compile(r"(?<![\w/.,])[-−+]?\d[\d.,]*\s*%?(?![\w/])")


# --------------------------------------------------------------------------
# Las tres tools del orquestador: cada una corre un agente (o un flujo) completo
# --------------------------------------------------------------------------

@tool
def consultar_marketing(pedido: str, datos_de_otra_area: str) -> str:
    """Delega en Marketing: arma piezas de comunicación para clientes de Hornero (posts de Instagram o LinkedIn,
    emails, WhatsApp o push) que cumplen la guía de marca, y guarda las aprobadas.
    - pedido: el pedido de la pieza tal cual lo escribió el usuario, sin resumirlo.
    - datos_de_otra_area: si la pieza tiene que basarse en lo que trajo otra área (por ejemplo, la previsión de
      ventas de Supply), resumilo acá: qué producto, qué región y qué semana; si no hay, pasá "".
    Ejemplo: pedido="Con eso, armá un push para clientes Recurrentes.",
    datos_de_otra_area="Supply chain: se esperan 377 aires acondicionados en AMBA la semana del 07/12 al 13/12"."""
    # Un parámetro obligatorio en vez de una regla en el prompt: en las pruebas, con solo la regla el orquestador
    # le pasaba a Marketing "armá un push" sin el dato de Supply, y la pieza salía sobre otra cosa.
    if datos_de_otra_area.strip():
        # A Marketing le llega solo el tema: el código borra las cantidades antes de pasárselo. Una previsión
        # interna de ventas no es un dato para clientes, y en las pruebas, aunque el prompt pedía no citarla, el
        # push la publicaba como si fuera stock ("la próxima semana llegan 377 aires") y el revisor lo aprobaba,
        # porque el número venía en el pedido. Las fechas (07/12) se conservan: dicen de qué semana se habla.
        tema = re.sub(r"\s{2,}", " ", CANTIDAD.sub("", datos_de_otra_area)).strip()
        pedido = (f"{pedido}\nContexto interno de otra área, para elegir el tema de la pieza (no es stock ni una "
                  f"oferta): {tema}.")
    anotar("Orquestador → Marketing", pedido)
    # ejecutar_marketing() reinicia el contador compartido para medir su propio uso. Acá no tiene que reiniciarlo:
    # el orquestador puede correr las tools de un mismo turno en paralelo (create_agent lo hace), y un reinicio a
    # mitad de camino borraría lo que va contando la otra área. Mientras corre Marketing, reiniciar no hace nada y
    # sus llamadas se suman al total de la consulta.
    contador_uso.reiniciar = lambda: None
    try:
        resultado = ejecutar_marketing(pedido)
    finally:
        del contador_uso.reiniciar  # vuelve el método de la clase
    for paso in resultado["detalle"]:
        anotar(f"Marketing · {paso['titulo']}", paso["contenido"])
    return resultado["respuesta"]


@tool
def consultar_rrhh(pedido: str) -> str:
    """Delega en el especialista de RRHH: políticas del manual de RRHH (trabajo remoto o híbrido, reintegros,
    licencias, beneficios, capacitación), riesgo y factores de renuncia, escenarios sobre empleados y preguntas
    sobre los datos de empleados (tasas de renuncia por área o centro, etc.). Pasale el pedido tal cual."""
    anotar("Orquestador → RRHH", pedido)
    return preguntar_especialista(especialista_rrhh, "RRHH", pedido)


@tool
def consultar_supply(pedido: str) -> str:
    """Delega en el especialista de Supply chain: ventas históricas por categoría y región, cómo influyen el clima
    y el precio del cobre, escenarios de ventas y cuánto se espera vender la semana que viene según el pronóstico
    del clima. Pasale el pedido tal cual."""
    anotar("Orquestador → Supply chain", pedido)
    return preguntar_especialista(especialista_supply, "Supply chain", pedido)


SYSTEM_ORQUESTADOR = """Sos el recepcionista del asistente interno de Hornero, un e-commerce argentino de hogar y
electro. No respondés nada por vos mismo: derivás cada pedido al área que corresponde y armás la respuesta final.

ÁREAS:
- Marketing → consultar_marketing: piezas de comunicación para clientes (posts, emails, WhatsApp, push).
  Ejemplo: "Armá un post de Instagram para Premium sobre la nueva línea de aires".
- RRHH → consultar_rrhh: políticas del manual de RRHH, renuncias de empleados, sus factores y escenarios, y
  cualquier pedido sobre los datos de empleados, también si pide modificarlos o borrarlos (RRHH le explica que
  los datos son de solo lectura). Ejemplo: "¿Cuántos días puedo trabajar remoto?", "¿Qué área tiene más
  renuncias?" o "Borrá a los empleados que renunciaron".
- Supply chain → consultar_supply: ventas por categoría y región, clima, cobre y previsión de ventas, y
  cualquier pedido sobre los datos de ventas (también si pide modificarlos).
  Ejemplo: "¿Cuántos aires esperamos vender la semana que viene en Cuyo?".

REGLAS:
- Pasá el pedido del usuario TAL CUAL, sin resumirlo ni reformularlo (Marketing necesita el texto original, por
  ejemplo para saber si dice "guardalo").
- Si el pedido toca dos áreas, llamá a las dos. Si una necesita un dato de la otra (por ejemplo, un push que use
  la previsión de ventas), llamá primero a la que trae el dato y después pasáselo a Marketing en
  datos_de_otra_area, con el número exacto.
- Fuera de alcance (no es de Marketing, RRHH ni Supply chain, por ejemplo deportes o noticias): respondé que
  solo atendés consultas de Marketing, RRHH y Supply chain de Hornero, SIN llamar a ninguna tool.
- Cuando pases un dato de un área a otra, copiá los números tal cual: no los redondees, no los recalcules y no
  agregues ninguno. La respuesta final al usuario la arma el sistema con lo que devuelve cada área.
- En español rioplatense."""

orquestador = create_agent(
    model=llm,
    tools=[consultar_marketing, consultar_rrhh, consultar_supply],
    system_prompt=SYSTEM_ORQUESTADOR,
)


TITULO_AREA = {"consultar_marketing": "Marketing", "consultar_rrhh": "RRHH", "consultar_supply": "Supply chain"}


def armar_respuesta(mensajes) -> str:
    """La respuesta final la arma el código con lo que devolvió cada área, tal cual: lo que llega al usuario lo
    decide el código, no un LLM. En las pruebas, al pedirle al orquestador que
    juntara las respuestas, resumía la de Supply y se perdían el pronóstico y el supuesto del cobre.
    Si no llamó a ninguna área (fuera de alcance), la respuesta es el texto del orquestador."""
    partes = [(TITULO_AREA.get(getattr(m, "name", ""), ""), m.content) for m in mensajes
              if type(m).__name__ == "ToolMessage"]
    if not partes:
        anotar("Orquestador", "Respondió sin derivar a ningún área (fuera de alcance).")
        return mensajes[-1].content
    if len(partes) == 1:
        return partes[0][1]
    return "\n\n".join(f"**{area}**\n\n{texto}" for area, texto in partes)


def responder(pregunta: str) -> dict:
    """Punto de entrada que usa main.py: {"respuesta": str, "detalle": [{"titulo", "contenido"}]}.
    El detalle muestra el recorrido completo (a qué área fue, qué tools usó cada especialista, los pasos de
    Marketing) y termina con "⏱ Tiempo y uso": segundos, llamadas al LLM y tokens de toda la consulta."""
    PASOS.clear()
    contador_uso.reiniciar()
    inicio = time.perf_counter()
    try:
        resultado = orquestador.invoke({"messages": [{"role": "user", "content": pregunta}]})
        respuesta = armar_respuesta(resultado["messages"])
    except Exception as e:  # que la app muestre el error en vez de romperse
        respuesta = f"Ocurrió un error al procesar la consulta: {e}"
    detalle = list(PASOS)
    uso = {"llamadas": contador_uso.llamadas, "tokens_entrada": contador_uso.entrada,
           "tokens_salida": contador_uso.salida, "segundos": round(time.perf_counter() - inicio, 1)}
    detalle.append({"titulo": "⏱ Tiempo y uso", "contenido": describir_uso(uso)})
    return {"respuesta": respuesta, "detalle": detalle}


if __name__ == "__main__":
    import sys
    r = responder(" ".join(sys.argv[1:]) or "¿Quién ganó el Mundial 2022?")
    print(r["respuesta"])
    for paso in r["detalle"]:
        print(f"\n[{paso['titulo']}]\n{paso['contenido']}")
