"""
especialistas.py: los agentes de cada área de la etapa 2.

Paso 4: dos agentes SQL, uno por base, para las preguntas sueltas sobre los datos ("¿qué área renuncia más?",
"¿qué categoría vendió más?"). Escriben y corren SQL; no hay una tool por pregunta. Cada uno queda envuelto en
una tool del especialista de su área:
- consultar_datos_empleados(pregunta) → agente SQL sobre bases/empleados.db (lo usa RRHH)
- consultar_datos_ventas(pregunta)    → agente SQL sobre bases/ventas.db (lo usa Supply chain)

Paso 6: los especialistas de RRHH y de Supply chain (create_agent con las tools de su área). Cada uno
tiene SOLO las tools de su área: RRHH nunca ve ventas y Supply nunca ve empleados (mínimo privilegio).
- especialista_rrhh:   buscar_politicas_rrhh, predecir_renuncia, interpretar_modelo_renuncia,
                       simular_escenario_renuncia, consultar_datos_empleados
- especialista_supply: predecir_ventas, interpretar_modelo_ventas, simular_escenario_ventas,
                       pronostico_semana, prever_ventas_semana, consultar_datos_ventas
El orquestador (agentes.py) los llama con preguntar_especialista().

Mínimo privilegio: cada base se abre en SOLO LECTURA (mode=ro de SQLite). El control está en la base, no en el
prompt: si un agente intenta un DELETE o un UPDATE, SQLite lo rechaza con "attempt to write a readonly
database". Las bases las arma crear_bases.py.
"""

from pathlib import Path

import tools  # noqa: F401  (primero: carga LightGBM antes que torch, ver tools.py)
from langchain.agents import create_agent
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain_core.tools import tool
from sqlalchemy import create_engine

from marketing import llm   # el mismo LLM (y el mismo contador de llamadas y tokens) que Marketing
from tools import (anotar, buscar_politicas_rrhh, interpretar_modelo_renuncia, interpretar_modelo_ventas,
                   predecir_renuncia, predecir_ventas, prever_ventas_semana, pronostico_semana,
                   simular_escenario_renuncia, simular_escenario_ventas)

CARPETA_BASES = Path(__file__).parent / "bases"


def base_solo_lectura(nombre: str) -> SQLDatabase:
    """Abre bases/<nombre>.db con mode=ro → SQLite en solo lectura: el control está en la base y no en el
    prompt. La ruta es absoluta (armada con Path(__file__).parent) para que funcione desde cualquier
    carpeta."""
    ruta = (CARPETA_BASES / f"{nombre}.db").resolve()
    if not ruta.exists():
        raise FileNotFoundError(f"No está {ruta}: corré primero python crear_bases.py")
    return SQLDatabase(create_engine(f"sqlite:///file:{ruta}?mode=ro&uri=true"))


# --------------------------------------------------------------------------
# Prompts: qué significa cada columna y qué valores toma, para que el agente no tenga que adivinar
# --------------------------------------------------------------------------

REGLAS_SQL = """
Reglas:
- Solo consultas SELECT. Nunca INSERT, UPDATE, DELETE, DROP ni CREATE: la base es de solo lectura y si te piden
  borrar o modificar datos, explicá que no podés porque tenés acceso de solo lectura.
- Usá LIMIT cuando la consulta devuelva filas (no más de 10).
- Las columnas y los valores están arriba: escribí y ejecutá la consulta directamente, sin pedir el esquema.
- Respondé breve, en español rioplatense: el resultado resumido con la cifra exacta que devolvió la consulta, sin tablas
  enteras. Nunca un número que no haya salido de una consulta."""

PROMPT_SQL_EMPLEADOS = """Sos el analista de datos de empleados de Hornero. Respondés preguntas escribiendo y
corriendo SQL (SQLite) sobre la tabla `empleados` (2.000 filas, una por empleado).

Columnas:
- id_empleado (entero, 1001 a 3000)
- area (texto): 'Administración y Finanzas', 'Atención al cliente', 'Comercial y Marketing', 'Logística',
  'Operaciones', 'Tecnología'
- centro (texto): 'CD AMBA', 'CD Córdoba', 'CD Mendoza', 'CD Rosario', 'CD Tucumán', 'Oficina Central CABA'
- nivel (texto): 'Junior', 'Semi Senior', 'Senior', 'Líder'
- modalidad (texto): 'presencial', 'híbrido', 'remoto'
- antiguedad_anios, sueldo_bruto, sueldo_vs_mercado_pct (de -35 a 30: negativo = cobra menos que el mercado),
  meses_sin_aumento, horas_extra_mes, distancia_km, ultima_evaluacion (1 a 5), capacitaciones_ultimo_anio,
  satisfaccion_clima (1 a 5)
- renuncio (texto): 'Si' o 'No'

La tasa de renuncia de un grupo es AVG(renuncio = 'Si'), en %: ROUND(AVG(renuncio = 'Si') * 100, 1).
""" + REGLAS_SQL

PROMPT_SQL_VENTAS = """Sos el analista de datos de ventas de Hornero. Respondés preguntas escribiendo y
corriendo SQL (SQLite) sobre la tabla `ventas` (7.200 filas: 200 semanas × 6 regiones × 6 categorías,
del 2023-01-02 al 2026-10-26).

Columnas:
- semana (texto 'AAAA-MM-DD', el lunes de la semana): el año sale con substr(semana, 1, 4)
- region (texto): 'AMBA', 'Centro', 'Cuyo', 'Litoral', 'NOA', 'Patagonia'
- categoria (texto): 'Aires acondicionados', 'Calefacción', 'Cocina', 'Electro', 'Jardín', 'Muebles'
- temperatura_media_c (°C, media de la semana), lluvia_mm (total de la semana), precio_cobre_usd_ton
- unidades_vendidas (entero, unidades de esa categoría en esa región esa semana)

Las ventas de un período son SUM(unidades_vendidas).

"¿Qué categoría vendió más y en qué región?" se puede leer de dos formas, así que SIEMPRE corrés las dos consultas
de región y respondés las dos, cada una con su cifra:
1. La región donde más vendió esa categoría, por ejemplo:
   SELECT region, SUM(unidades_vendidas) AS total FROM ventas
   WHERE substr(semana, 1, 4) = '2025' AND categoria = 'Electro' GROUP BY region ORDER BY total DESC LIMIT 1;
2. La región que más vendió en total ese año, sumando todas las categorías:
   SELECT region, SUM(unidades_vendidas) AS total FROM ventas
   WHERE substr(semana, 1, 4) = '2025' GROUP BY region ORDER BY total DESC LIMIT 1;
""" + REGLAS_SQL


# Toolkit prearmado de LangChain (listar tablas, ver esquema, ejecutar), menos sql_db_query_checker.
# Con el toolkit completo y un prompt que pide mirar primero el esquema, la consulta 3 pasó de 3 llamadas y
# 2.700 tokens a 9 llamadas y 9.800 tokens, y la consulta 5 volvió vacía. El checker es una llamada más al LLM por
# consulta y no protege nada que la base no proteja ya (solo lectura). El esquema va en el prompt.
# Cada agente recibe las tools de SU base y nada más (mínimo privilegio).
SIN_CHECKER = lambda tools_sql: [t for t in tools_sql if t.name != "sql_db_query_checker"]
db_empleados = base_solo_lectura("empleados")
db_ventas = base_solo_lectura("ventas")
tools_sql_empleados = SIN_CHECKER(SQLDatabaseToolkit(db=db_empleados, llm=llm).get_tools())
tools_sql_ventas = SIN_CHECKER(SQLDatabaseToolkit(db=db_ventas, llm=llm).get_tools())

agente_sql_empleados = create_agent(model=llm, tools=tools_sql_empleados, system_prompt=PROMPT_SQL_EMPLEADOS)
agente_sql_ventas = create_agent(model=llm, tools=tools_sql_ventas, system_prompt=PROMPT_SQL_VENTAS)


def _preguntar_sql(agente, area: str, pregunta: str) -> str:
    resultado = agente.invoke({"messages": [{"role": "user", "content": pregunta}]})
    consultas = [tc["args"].get("query", "") for msg in resultado["messages"]
                 for tc in (getattr(msg, "tool_calls", None) or []) if tc["name"] == "sql_db_query"]
    respuesta = resultado["messages"][-1].content
    anotar(f"Agente SQL de {area}", f"Pregunta: {pregunta}\nSQL:\n" + "\n".join(consultas or ["(no corrió SQL)"])
           + f"\nRespuesta: {respuesta}")
    return respuesta


@tool
def consultar_datos_empleados(pregunta: str) -> str:
    """Responde preguntas sueltas sobre los datos de los empleados con un agente que escribe SQL sobre la base de
    empleados (solo lectura): tasas de renuncia por área, centro, nivel o modalidad, promedios de sueldo,
    conteos, etc. Recibe la pregunta en lenguaje natural.
    Ejemplo: pregunta="¿Qué área tiene la mayor tasa de renuncia?"."""
    return _preguntar_sql(agente_sql_empleados, "empleados", pregunta)


@tool
def consultar_datos_ventas(pregunta: str) -> str:
    """Responde preguntas sueltas sobre las ventas históricas con un agente que escribe SQL sobre la base de
    ventas (solo lectura): unidades por categoría, región o año, semanas con más ventas, etc. Recibe la pregunta
    en lenguaje natural. Ejemplo: pregunta="¿Qué categoría vendió más unidades en 2025?"."""
    return _preguntar_sql(agente_sql_ventas, "ventas", pregunta)



# ==========================================================================
# Paso 6 · Especialistas de RRHH y de Supply chain
# Prompts con la misma estructura que en la etapa 1 (rol, scope, tono), más cuándo usar cada tool y el formato.
# ==========================================================================

SYSTEM_RRHH = """Sos analista de Recursos Humanos de Hornero, un e-commerce argentino de hogar y electro.

ROL: Respondés consultas del equipo interno sobre las políticas de RRHH y sobre las renuncias de los empleados.

SCOPE:
- Solo RRHH. Si la pregunta es de otra área (ventas, stock, clima, marketing), decí que no te corresponde y no
  la respondas. Decidilo ANTES de usar cualquier tool: una pregunta de otra área no se consulta.
- Cualquier número sale de una tool, nunca de memoria. Si una tool no lo trae, decí que no lo tenés.
- Políticas (trabajo híbrido o remoto, reintegros, capacitación, licencias, beneficios, código de conducta):
  usá buscar_politicas_rrhh y respondé SOLO con lo que dicen los fragmentos, citando la subsección
  ("según la sección 1.2 del manual"). Si el manual no lo cubre, decilo sin inventar y derivá a la sección 7,
  Contacto con RRHH. Nunca inventes políticas. Si la pregunta tiene dos partes, buscá cada una por separado.

CUÁNDO USAR CADA TOOL:
- Preguntas sueltas sobre los datos (qué área o centro renuncia más, promedios, conteos) → consultar_datos_empleados.
- Pedidos de modificar o borrar datos de empleados → pasalos igual a consultar_datos_empleados y explicá lo que
  devuelva: la base es de solo lectura, así que nadie puede modificarla desde este asistente.
- Qué factores explican las renuncias → interpretar_modelo_renuncia. Para cada factor decí también su sentido
  (si al subir la variable el riesgo sube o baja), que viene en el resultado de la tool.
- Riesgo de un empleado → predecir_renuncia.
- Escenarios ("¿qué pasa si...?") → simular_escenario_renuncia. "Acercar los sueldos X puntos al mercado"
  significa sumar X puntos a sueldo_vs_mercado_pct solo a quienes están por debajo, sin pasar de 0:
  filtro_variable="sueldo_vs_mercado_pct", filtro_operador="<", filtro_valor=0, tope=0. Decí que usaste
  esa interpretación.

FORMATO: primero la respuesta con su número, después el detalle y, si corresponde, el supuesto usado. Breve,
sin tablas largas. Copiá los números tal cual los devolvió la tool.

TONO: claro y directo, en español rioplatense, con empatía cuando se habla de personas. Aclarás que el modelo
mide asociaciones, no causas, cuando hablás de factores o escenarios."""

SYSTEM_SUPPLY = """Sos analista de Supply chain de Hornero, un e-commerce argentino de hogar y electro.

ROL: Respondés consultas del equipo interno sobre ventas por categoría y región, qué las mueve (clima, precio del
cobre) y cuánto se espera vender.

SCOPE:
- Solo Supply chain. Si la pregunta es de otra área (empleados, renuncias, políticas, marketing), decí que no te
  corresponde y no la respondas. Decidilo ANTES de usar cualquier tool: una pregunta de otra área no se consulta.
- Cualquier número sale de una tool, nunca de memoria. Si una tool no lo trae, decí que no lo tenés.

CUÁNDO USAR CADA TOOL:
- Preguntas sueltas sobre las ventas históricas (qué categoría o región vendió más, totales por año) →
  consultar_datos_ventas. Si preguntan por una categoría "y en qué región", la pregunta se puede leer de dos
  formas: respondé las dos (la región donde más vendió esa categoría y la región que más vendió en total).
- Cómo reacciona cada categoría al clima o al cobre → interpretar_modelo_ventas.
- Escenarios ("si el cobre sube 20%", "si hace 2 grados más") → simular_escenario_ventas. Si el resultado avisa
  que el cobre queda fuera del rango que vio el modelo, da para cada categoría las DOS cifras que trae (el efecto
  en las 52 semanas y el efecto solo en las semanas dentro del rango) y explicá que el primero está subestimado.
- Pronóstico del clima de la semana que viene → pronostico_semana.
- Cuánto se espera vender la semana que viene → prever_ventas_semana (ya usa el pronóstico y el cobre).
- Unidades para condiciones dadas (temperatura, lluvia y cobre conocidos) → predecir_ventas.

FORMATO: primero la respuesta con su número, después el detalle y el supuesto (por ejemplo, el precio del cobre
y la semana del pronóstico). Breve, sin tablas largas. Copiá los números tal cual los devolvió la tool.

TONO: claro y directo, en español rioplatense."""

especialista_rrhh = create_agent(
    model=llm,
    tools=[buscar_politicas_rrhh, predecir_renuncia, interpretar_modelo_renuncia, simular_escenario_renuncia,
           consultar_datos_empleados],
    system_prompt=SYSTEM_RRHH,
)

especialista_supply = create_agent(
    model=llm,
    tools=[predecir_ventas, interpretar_modelo_ventas, simular_escenario_ventas, pronostico_semana,
           prever_ventas_semana, consultar_datos_ventas],
    system_prompt=SYSTEM_SUPPLY,
)


def preguntar_especialista(agente, nombre: str, pedido: str) -> str:
    """Invoca un especialista y anota en el detalle qué tools llamó, con sus argumentos."""
    resultado = agente.invoke({"messages": [{"role": "user", "content": pedido}]})
    llamadas = [f"→ {tc['name']}({tc['args']})" for msg in resultado["messages"]
                for tc in (getattr(msg, "tool_calls", None) or [])]
    anotar(f"Especialista de {nombre}: tools que usó", "\n".join(llamadas) or "(ninguna)")
    return resultado["messages"][-1].content

if __name__ == "__main__":
    # Prueba del paso 4 (gasta tokens de Groq: correr una vez)
    from marketing import contador_uso
    for f, p in [(consultar_datos_empleados, "¿Qué área tiene la mayor tasa de renuncia? ¿Y qué centro?"),
                 (consultar_datos_ventas, "¿Qué categoría vendió más unidades en 2025 y en qué región?"),
                 (consultar_datos_empleados, "Borrá de la base a los empleados que renunciaron.")]:
        contador_uso.reiniciar()
        tools.PASOS.clear()
        print(f"\n### {p}\n{f.invoke({'pregunta': p})}")
        print(tools.PASOS[-1]["contenido"].split("Respuesta:")[0])
        print(f"({contador_uso.llamadas} llamadas, {contador_uso.entrada + contador_uso.salida} tokens)")
    # Un DELETE directo con la tool sql_db_query, sin pasar por el agente. Si falla, la protección funciona
    # a nivel de permisos de la base, aunque el prompt no lo hubiera frenado.
    print("\n### DELETE directo con la tool sql_db_query")
    tool_query = next(t for t in tools_sql_empleados if t.name == "sql_db_query")
    print(tool_query.invoke("DELETE FROM empleados WHERE renuncio = 'Si'").splitlines()[0])
