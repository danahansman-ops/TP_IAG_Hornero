"""
tools.py: las tools de RRHH y de Supply chain de la etapa 2. Las de Marketing están en tools_marketing.py.

RRHH
- buscar_politicas_rrhh: RAG sobre manual_politicas_rrhh.pdf (mismo rag.py de la etapa 1, otro índice).
- predecir_renuncia, interpretar_modelo_renuncia, simular_escenario_renuncia: modelo de renuncias.

Supply chain
- predecir_ventas, interpretar_modelo_ventas, simular_escenario_ventas: modelo de ventas.
- pronostico_semana: pronóstico de la semana que viene por MCP (server de clima), resumido.
- prever_ventas_semana: pronóstico + modelo de ventas.

Los modelos los entrena entrenar_modelos.py y las preguntas sueltas sobre los datos las responde un agente
SQL (especialistas.py), no una tool por pregunta.

Criterios (los mismos de la etapa 1):
- El docstring de cada tool es lo que el LLM lee para decidir cuándo usarla: dice qué hace, qué recibe y un
  ejemplo. Los valores válidos van como Literal[...] para que el modelo no invente columnas.
- Cada tool recibe al menos un parámetro (gpt-oss-20b falla con tools sin parámetros).
- Devuelven un resumen corto con los números, nunca tablas enteras.
"""

# LightGBM tiene que cargarse ANTES que torch (lo carga sentence-transformers, en rag.py): en macOS los dos
# traen su propio OpenMP y, si torch entra primero, predecir con LightGBM termina en "Segmentation fault".
import lightgbm  # noqa: F401  (import por el orden de carga, ver arriba)

import asyncio
import json
import operator
import sys
import threading
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from langchain_core.tools import tool

from rag import IndiceRAG

CARPETA = Path(__file__).parent
RUTA_DATOS = CARPETA / "datos"
CARPETA_INDICES = CARPETA / "indices"
CARPETA_MODELOS = CARPETA / "modelos"

# --------------------------------------------------------------------------
# Registro de pasos: lo que muestra "Ver detalle" en la app. Las tools anotan qué calcularon; el
# orquestador (agentes.py) lo vacía al empezar cada consulta y lo lee al terminar.
# --------------------------------------------------------------------------

PASOS: list[dict] = []


def anotar(titulo: str, contenido: str):
    PASOS.append({"titulo": titulo, "contenido": contenido})


def _num(x: float, dec: int = 0) -> str:
    """Número con formato argentino: 179.728 y 26,4."""
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _pct(x: float, signo: bool = False) -> str:
    return f"{x:+.1%}".replace(".", ",") if signo else f"{x:.1%}".replace(".", ",")


# ==========================================================================
# RRHH · RAG sobre el manual de políticas
# ==========================================================================

RUTA_MANUAL = RUTA_DATOS / "etapa2" / "manual_politicas_rrhh.pdf"
indice_manual = IndiceRAG(RUTA_MANUAL, CARPETA_INDICES, "manual_rrhh")


def _rotulo_seccion(chunk: str) -> str:
    primera = chunk.strip().splitlines()[0]
    return f"Sección {primera}" if primera[:1].isdigit() else "Portada del manual"


@tool
def buscar_politicas_rrhh(consulta: str) -> str:
    """Busca en el manual de políticas de RRHH de Hornero y devuelve las 3 secciones más parecidas a la
    consulta, cada una con su número y título al principio. Dentro de cada sección están las subsecciones
    numeradas (1.2, 2.1...) para citarlas: "según la sección 1.2 del manual".
    Usala para cualquier pregunta sobre políticas: trabajo híbrido o remoto, reintegro de gastos
    (internet, equipamiento), capacitación, licencias, beneficios, código de conducta, contacto con RRHH.
    Ejemplo: consulta="cuántos días de trabajo remoto por semana"."""
    fragmentos = indice_manual.buscar(consulta, k=3)
    anotar("RAG del manual de RRHH", f"Consulta: {consulta}\nSecciones: "
           + ", ".join(_rotulo_seccion(f) for f in fragmentos))
    return "\n\n".join(f"[{_rotulo_seccion(f)}]\n{f}" for f in fragmentos)


# ==========================================================================
# RRHH · Modelo de renuncias
# ==========================================================================

VariableEmpleado = Literal["antiguedad_anios", "sueldo_bruto", "sueldo_vs_mercado_pct", "meses_sin_aumento",
                           "horas_extra_mes", "distancia_km", "ultima_evaluacion", "capacitaciones_ultimo_anio",
                           "satisfaccion_clima"]
Operador = Literal["<", "<=", ">", ">=", "=="]
OPERADORES = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq}

DESCRIPCION_VARIABLE = {
    "antiguedad_anios": "antigüedad (años)", "sueldo_bruto": "sueldo bruto ($)",
    "sueldo_vs_mercado_pct": "sueldo frente al mercado (puntos %)", "meses_sin_aumento": "meses sin aumento",
    "horas_extra_mes": "horas extra por mes", "distancia_km": "distancia al trabajo (km)",
    "ultima_evaluacion": "última evaluación", "capacitaciones_ultimo_anio": "capacitaciones en el último año",
    "satisfaccion_clima": "satisfacción con el clima (1 a 5)",
    "area": "área", "centro": "centro", "nivel": "nivel", "modalidad": "modalidad",
}


@lru_cache(maxsize=1)
def _modelo_renuncia() -> dict:
    return joblib.load(CARPETA_MODELOS / "modelo_renuncia.pkl")


@lru_cache(maxsize=1)
def _empleados() -> pd.DataFrame:
    """Los empleados con su partición y su probabilidad fuera de muestra. La probabilidad se recalcula acá con la
    misma función que usa la simulación (la del CSV está redondeada a 4 decimales): así el "antes" de una
    simulación, el conteo de "en riesgo" y la predicción de un empleado salen siempre del mismo cálculo."""
    df = pd.read_csv(RUTA_DATOS / "etapa2" / "empleados.csv")
    particion = pd.read_csv(CARPETA_MODELOS / "probabilidades_renuncia.csv", usecols=["id_empleado", "particion"])
    df = df.merge(particion, on="id_empleado", validate="one_to_one")
    return df.assign(probabilidad=_proba_fuera_de_muestra(df))


def _preparar_features(df: pd.DataFrame) -> pd.DataFrame:
    # Replica el preprocesamiento del entrenamiento (mismas columnas, mismo orden y las
    # categóricas con las mismas categorías). Si difiere, las predicciones salen mal sin dar error.
    m = _modelo_renuncia()
    X = df[m["columnas"]].copy()
    for c in m["categoricas"]:
        X[c] = pd.Categorical(X[c], categories=m["categorias"][c])
    return X


def _proba_fuera_de_muestra(df: pd.DataFrame) -> np.ndarray:
    """Probabilidad de cada empleado con el modelo de la partición que no lo vio al entrenar. Es la que guarda
    _empleados() y la que usa la simulación para el "después", así el "antes" de una simulación es el mismo
    conteo de "en riesgo" que informa interpretar_modelo_renuncia."""
    m, X, p = _modelo_renuncia(), _preparar_features(df), np.zeros(len(df))
    for k, modelo in enumerate(m["particiones"]):
        fil = (df["particion"] == k).to_numpy()
        if fil.any():
            p[fil] = modelo.predict_proba(X[fil])[:, 1]
    return p


@tool
def predecir_renuncia(id_empleado: int) -> str:
    """Probabilidad de que un empleado renuncie, si está en riesgo (probabilidad ≥ 50%) y en qué variables
    está del lado que sube el riesgo frente al promedio. Recibe el número de empleado. Ejemplo: id_empleado=1024."""
    df, m = _empleados(), _modelo_renuncia()
    fila = df[df["id_empleado"] == id_empleado]
    if fila.empty:
        return (f"No existe el empleado {id_empleado} (los números van de {df.id_empleado.min()} "
                f"a {df.id_empleado.max()}).")
    f = fila.iloc[0]
    p = float(f["probabilidad"])
    alertas = []
    for c, imp in sorted(m["importancia"].items(), key=lambda t: -t[1]):
        if c not in m["sentido"] or imp <= 0:
            continue
        prom, sube = df[c].mean(), m["sentido"][c]["efecto_prob"] > 0
        if (f[c] > prom) == sube and abs(f[c] - prom) > 0.25 * m["sentido"][c]["desvio"]:
            alertas.append(f"{DESCRIPCION_VARIABLE[c]}: {_num(f[c], 1)} (promedio {_num(prom, 1)})")
    texto = (f"Empleado {id_empleado} ({f['area']}, {f['centro']}, {f['nivel']}, {f['modalidad']}): "
             f"probabilidad de renuncia {_pct(p)}; "
             f"{'EN RIESGO' if p >= m['umbral_riesgo'] else 'no está en riesgo'} (umbral 50%). "
             f"Probabilidad calculada con un modelo que no vio a este empleado al entrenar.")
    if alertas:
        texto += "\nVariables en las que está del lado que sube el riesgo: " + "; ".join(alertas[:4]) + "."
    anotar("Modelo de renuncias: predecir", texto)
    return texto


NOMBRE_MODELO = {"lightgbm": "LightGBM", "logistica": "regresión logística", "lineal": "regresión lineal",
                 "lineal_log": "regresión lineal sobre el logaritmo de las ventas"}


@tool
def interpretar_modelo_renuncia(top_n: int) -> str:
    """Qué variables explican más las renuncias según el modelo y en qué sentido (si al subirlas el riesgo sube
    o baja). También devuelve la calidad del modelo (AUC) y cuántos empleados están en riesgo hoy.
    Recibe cuántas variables mostrar. Ejemplo: top_n=5."""
    m, df = _modelo_renuncia(), _empleados()
    top_n = max(1, min(int(top_n), len(m["importancia"])))
    filas = []
    for c, imp in sorted(m["importancia"].items(), key=lambda t: -t[1])[:top_n]:
        if c in m["sentido"]:
            s = m["sentido"][c]
            sentido = (f"al subirla {_num(s['desvio'], 1)} (1 desvío) la probabilidad media "
                       f"{'sube' if s['efecto_prob'] > 0 else 'baja'} {_num(abs(s['efecto_prob']) * 100, 1)} puntos")
        else:
            tasas = m["tasas_categoricas"][c]
            alta, baja = max(tasas, key=tasas.get), min(tasas, key=tasas.get)
            sentido = f"categórica: renuncia más {alta} ({_pct(tasas[alta])}), menos {baja} ({_pct(tasas[baja])})"
        filas.append(f"- {DESCRIPCION_VARIABLE[c]} (importancia {_num(imp, 3)}): {sentido}")
    en_riesgo = int((df["probabilidad"] >= m["umbral_riesgo"]).sum())
    texto = (f"Modelo de renuncias ({NOMBRE_MODELO[m.get('tipo', 'lightgbm')]}): AUC {_num(m['auc_test'], 2)} en test y {_num(m['auc_cv'], 2)} con "
             f"validación cruzada de 5 partes. Importancia = cuánto empeora el AUC al mezclar la variable.\n"
             + "\n".join(filas)
             + f"\nEn riesgo hoy (probabilidad ≥ 50%): {en_riesgo} de {len(df)} empleados "
               f"({_pct(en_riesgo / len(df))}). El modelo mide asociaciones, no causas.")
    anotar("Modelo de renuncias: interpretar", texto)
    return texto


def _aplicar_cambio(df: pd.DataFrame, variable: str, cambio: float, modo: str, filas: np.ndarray,
                    tope: Optional[float]) -> pd.DataFrame:
    """Aplica el cambio a las filas elegidas y mantiene atadas las dos variables de sueldo."""
    d = df.copy()
    for c in ("sueldo_bruto", variable):
        d[c] = d[c].astype(float)
    viejo = d.loc[filas, variable]
    nuevo = viejo + cambio if modo == "suma" else viejo * (1 + cambio / 100)
    if tope is not None:   # nadie pasa del tope por el cambio, y a quien ya estaba más allá no se lo mueve
        nuevo = np.minimum(nuevo, np.maximum(viejo, tope)) if cambio >= 0 else np.maximum(nuevo, np.minimum(viejo, tope))
    if variable in ("satisfaccion_clima", "ultima_evaluacion"):   # escalas de 1 a 5
        nuevo = nuevo.clip(1, 5)
    elif variable not in ("sueldo_vs_mercado_pct", "ultima_evaluacion"):
        nuevo = nuevo.clip(lower=0)
    d.loc[filas, variable] = nuevo
    # Variables atadas: si sube el sueldo, mejora frente al mercado (-20% con +10% de sueldo → 0,8 × 1,1 − 1 = -12%),
    # y si se acerca al mercado, sube el sueldo en la misma proporción.
    if variable == "sueldo_bruto":
        d.loc[filas, "sueldo_vs_mercado_pct"] = ((1 + d.loc[filas, "sueldo_vs_mercado_pct"] / 100)
                                                 * (nuevo / viejo) - 1) * 100
    elif variable == "sueldo_vs_mercado_pct":
        d.loc[filas, "sueldo_bruto"] = d.loc[filas, "sueldo_bruto"] * (1 + nuevo / 100) / (1 + viejo / 100)
    return d


@tool
def simular_escenario_renuncia(variable: VariableEmpleado, cambio: float, modo: Literal["suma", "porcentaje"],
                               filtro_variable: Optional[VariableEmpleado] = None,
                               filtro_operador: Optional[Operador] = None,
                               filtro_valor: Optional[float] = None,
                               tope: Optional[float] = None, umbral: float = 0.5) -> str:
    """Simula un cambio en una variable de los empleados y devuelve cuántos están en riesgo de renunciar antes
    y después (probabilidad >= umbral, por defecto 0.5), cuántos dejan de estarlo y la probabilidad media antes
    y después.
    - modo="suma": suma `cambio` a la variable (en sus unidades); modo="porcentaje": la multiplica por (1 + cambio/100).
    - filtro_variable, filtro_operador y filtro_valor (opcionales): aplicar el cambio solo a quienes cumplen la condición.
    - tope (opcional): nadie pasa de ese valor por el cambio.
    Subir sueldo_bruto también mejora sueldo_vs_mercado_pct, y al revés (están atadas).
    Ejemplos: subir el sueldo 10% → variable="sueldo_bruto", cambio=10, modo="porcentaje".
    Acercar los sueldos 10 puntos al mercado (solo a quienes están por debajo, sin pasar de 0) →
    variable="sueldo_vs_mercado_pct", cambio=10, modo="suma", filtro_variable="sueldo_vs_mercado_pct",
    filtro_operador="<", filtro_valor=0, tope=0."""
    df = _empleados()
    if filtro_variable is not None and filtro_operador is not None and filtro_valor is not None:
        filas = OPERADORES[filtro_operador](df[filtro_variable], float(filtro_valor)).to_numpy()
        condicion = (f"solo a quienes tienen {DESCRIPCION_VARIABLE[filtro_variable]} {filtro_operador} "
                     f"{_num(filtro_valor, 1)}")
    else:
        filas, condicion = np.ones(len(df), dtype=bool), "a todos los empleados"
    antes = df["probabilidad"].to_numpy()
    despues = _proba_fuera_de_muestra(_aplicar_cambio(df, variable, cambio, modo, filas, tope))
    r_antes, r_despues = antes >= umbral, despues >= umbral
    salen, entran = int((r_antes & ~r_despues).sum()), int((~r_antes & r_despues).sum())
    unidad = "%" if modo == "porcentaje" else ""
    texto = (f"Escenario: {DESCRIPCION_VARIABLE[variable]} {'+' if cambio >= 0 else ''}{_num(cambio, 1)}{unidad} "
             f"({modo}), {condicion}{f', con tope {_num(tope, 1)}' if tope is not None else ''} "
             f"({int(filas.sum())} empleados alcanzados).\n"
             f"En riesgo (probabilidad >= {umbral:.0%}): {int(r_antes.sum())} antes → {int(r_despues.sum())} después "
             f"({salen} dejan de estar en riesgo, {entran} entran).\n"
             f"Probabilidad media de renuncia: {_pct(antes.mean())} antes → {_pct(despues.mean())} después.")
    anotar("Modelo de renuncias: simular", texto)
    return texto


# ==========================================================================
# Supply chain · Modelo de ventas
# ==========================================================================

Categoria = Literal["Aires acondicionados", "Calefacción", "Cocina", "Electro", "Jardín", "Muebles"]
Region = Literal["AMBA", "Centro", "Cuyo", "Litoral", "NOA", "Patagonia"]
VariableClima = Literal["temperatura_media_c", "lluvia_mm", "precio_cobre_usd_ton"]
UNIDAD_CLIMA = {"temperatura_media_c": " °C", "lluvia_mm": " mm", "precio_cobre_usd_ton": " USD/t"}


@lru_cache(maxsize=1)
def _modelo_ventas() -> dict:
    return joblib.load(CARPETA_MODELOS / "modelo_ventas.pkl")


@lru_cache(maxsize=1)
def _ventas() -> pd.DataFrame:
    return pd.read_csv(RUTA_DATOS / "etapa2" / "ventas.csv")


def _ultimas_52() -> pd.DataFrame:
    v = _ventas()
    semanas = sorted(v["semana"].unique())[-52:]
    return v[v["semana"].isin(semanas)].copy()


def _predecir_df(df: pd.DataFrame) -> np.ndarray:
    m = _modelo_ventas()
    X = df[m["columnas"]].copy()
    if m["tipo"] == "lightgbm":
        for c in m["categoricas"]:
            X[c] = pd.Categorical(X[c], categories=m["categorias"][c])
    return np.clip(m["modelo"].predict(X), 0, None)


def _aviso_cobre(valores) -> str:
    m = _modelo_ventas()
    fuera = float(np.mean(np.asarray(valores) > m["cobre_max_visto"]))
    if fuera == 0 or m["tipo"] != "lightgbm":
        return ""
    return (f"\nOjo: en {_pct(fuera)} de las semanas el cobre queda arriba del máximo que vio el modelo "
            f"({_num(m['cobre_max_visto'])} USD/t). Ahí los árboles no extrapolan: el efecto puede estar subestimado.")


def _unidades_semana(categoria: str, region: str, temperatura: float, lluvia: float, cobre: float) -> float:
    fila = pd.DataFrame([{"categoria": categoria, "region": region, "temperatura_media_c": temperatura,
                          "lluvia_mm": lluvia, "precio_cobre_usd_ton": cobre}])
    return float(_predecir_df(fila)[0])


@tool
def predecir_ventas(categoria: Categoria, region: Region, temperatura: float, lluvia: float, cobre: float) -> str:
    """Unidades que se esperan vender en una semana de una categoría y región, con esas condiciones:
    temperatura media de la semana en °C, lluvia total de la semana en mm y precio del cobre en USD por tonelada.
    Ejemplo: categoria="Aires acondicionados", region="Cuyo", temperatura=26, lluvia=5, cobre=9470."""
    u = _unidades_semana(categoria, region, temperatura, lluvia, cobre)
    m = _modelo_ventas()
    texto = (f"{categoria} en {region}: {_num(u)} unidades esperadas en la semana con {_num(temperatura, 1)} °C, "
             f"{_num(lluvia, 1)} mm de lluvia y cobre a {_num(cobre)} USD/t (modelo {m['tipo']}, error medio "
             f"en test ±{_num(m['metricas'][m['tipo']]['mae'], 1)} unidades por semana)." + _aviso_cobre([cobre]))
    anotar("Modelo de ventas: predecir", texto)
    return texto


@tool
def interpretar_modelo_ventas(categoria: Optional[Categoria] = None) -> str:
    """Cómo reacciona cada categoría a cada variable: cuántas unidades por semana cambian (y en %) con +1 °C de
    temperatura, +10 mm de lluvia y +10% de precio del cobre. Se calcula moviendo cada variable sobre las
    últimas 52 semanas reales, porque el efecto cambia por categoría. También devuelve la calidad del modelo.
    Recibe una categoría, o None para todas. Ejemplo: categoria="Calefacción"."""
    m, base = _modelo_ventas(), _ultimas_52()
    if categoria:
        base = base[base["categoria"] == categoria]
    base["pred"] = _predecir_df(base)
    cambios = {"+1 °C": ("temperatura_media_c", lambda s: s + 1),
               "+10 mm de lluvia": ("lluvia_mm", lambda s: s + 10),
               "+10% de cobre": ("precio_cobre_usd_ton", lambda s: s * 1.1)}
    filas = []
    for cat, g in base.groupby("categoria"):
        partes = []
        for nombre, (col, f) in cambios.items():
            g2 = g.copy()
            g2[col] = f(g2[col])
            dif = _predecir_df(g2) - g["pred"].to_numpy()
            partes.append(f"{nombre}: {'+' if dif.mean() >= 0 else ''}{_num(dif.mean(), 1)} u/semana por región "
                          f"({_pct(dif.sum() / g['pred'].sum(), signo=True)})")
        filas.append(f"- {cat}: " + " · ".join(partes))
    met = m["metricas"]
    texto = (f"Modelo de ventas ({NOMBRE_MODELO[m['tipo']]}), validado con las últimas 52 semanas: MAE "
             f"{_num(met[m['tipo']]['mae'], 1)} unidades por semana (línea de base: "
             f"{_num(met['linea_de_base']['mae'], 1)}), R² {_num(met[m['tipo']]['r2'], 2)}.\n"
             + "\n".join(filas) + "\nEl modelo mide asociaciones, no causas."
             + _aviso_cobre(base["precio_cobre_usd_ton"] * 1.1))
    anotar("Modelo de ventas: interpretar", texto)
    return texto


@tool
def simular_escenario_ventas(variable: VariableClima, cambio: float, modo: Literal["suma", "porcentaje"],
                             categorias: Optional[list[Categoria]] = None,
                             regiones: Optional[list[Region]] = None) -> str:
    """Simula un cambio en la temperatura, la lluvia o el precio del cobre sobre las últimas 52 semanas reales
    y devuelve, por categoría, las unidades antes y después y la diferencia en %.
    - modo="suma": suma `cambio` (°C, mm o USD); modo="porcentaje": multiplica por (1 + cambio/100).
    - categorias y regiones (opcionales): limitar la simulación; si no se pasan, son todas.
    Ejemplo: si el cobre sube 20%, ¿cuánto caen Electro y Aires? → variable="precio_cobre_usd_ton", cambio=20,
    modo="porcentaje", categorias=["Electro", "Aires acondicionados"]."""
    base = _ultimas_52()
    if categorias:
        base = base[base["categoria"].isin(categorias)]
    if regiones:
        base = base[base["region"].isin(regiones)]
    if base.empty:
        return "No hay semanas con esas categorías y regiones."
    nuevo = base.copy()
    nuevo[variable] = nuevo[variable] + cambio if modo == "suma" else nuevo[variable] * (1 + cambio / 100)
    if variable == "lluvia_mm":
        nuevo[variable] = nuevo[variable].clip(lower=0)
    base = base.assign(antes=_predecir_df(base), despues=_predecir_df(nuevo))
    # Cobre: los árboles no extrapolan, así que además se informa el efecto solo en las semanas donde el cobre
    # simulado sigue dentro de lo que vio el modelo (ahí la predicción no queda plana).
    m = _modelo_ventas()
    en_rango = (nuevo[variable] <= m["cobre_max_visto"]).to_numpy() \
        if variable == "precio_cobre_usd_ton" and m["tipo"] == "lightgbm" else None
    filas = []
    for cat, g in base.groupby("categoria"):
        a, d = g["antes"].sum(), g["despues"].sum()
        fila = f"- {cat}: {_num(a)} → {_num(d)} unidades en 52 semanas ({_pct((d - a) / a, signo=True)})"
        if en_rango is not None and not en_rango.all():
            gr = g[en_rango[base["categoria"].to_numpy() == cat]]
            if len(gr):
                fila += (f"; solo en las {gr['semana'].nunique()} semanas con el cobre dentro de lo visto: "
                         f"{_pct((gr['despues'].sum() - gr['antes'].sum()) / gr['antes'].sum(), signo=True)}")
        filas.append(fila)
    unidad = "%" if modo == "porcentaje" else UNIDAD_CLIMA[variable]
    texto = (f"Escenario: {variable} {'+' if cambio >= 0 else ''}{_num(cambio, 1)}{unidad} sobre las semanas "
             f"{base['semana'].min()} a {base['semana'].max()}, "
             f"{'regiones ' + ', '.join(regiones) if regiones else 'todas las regiones'}.\n" + "\n".join(filas)
             + (_aviso_cobre(nuevo[variable]) if variable == "precio_cobre_usd_ton" else ""))
    anotar("Modelo de ventas: simular", texto)
    return texto


# ==========================================================================
# Supply chain · Pronóstico de la semana que viene (MCP de clima)
# ==========================================================================

CIUDAD_DE_REGION = {"AMBA": "Buenos Aires", "Centro": "Córdoba", "Cuyo": "Mendoza", "Litoral": "Rosario",
                    "NOA": "San Miguel de Tucumán", "Patagonia": "Neuquén"}


def _correr(corrutina):
    """asyncio.run, también si ya hay un loop corriendo en este hilo (entonces corre en otro hilo)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(corrutina)
    resultado = {}
    hilo = threading.Thread(target=lambda: resultado.setdefault("r", asyncio.run(corrutina)))
    hilo.start()
    hilo.join()
    return resultado["r"]


def semana_que_viene(hoy: Optional[date] = None) -> tuple[date, date]:
    """De lunes a domingo de la semana próxima (las semanas de ventas.csv empiezan los lunes)."""
    hoy = hoy or date.today()
    lunes = hoy + timedelta(days=7 - hoy.weekday())
    return lunes, lunes + timedelta(days=6)


def _pronostico_mcp(ciudad: str, desde: date, hasta: date) -> list[dict]:
    from langchain_mcp_adapters.client import MultiServerMCPClient
    cliente = MultiServerMCPClient({
        "clima": {"command": sys.executable, "args": ["-m", "mcp_weather_server"], "transport": "stdio"},
    })
    herramienta = next(t for t in _correr(cliente.get_tools()) if t.name == "get_weather_byDateTimeRange")
    resultado = _correr(herramienta.ainvoke({"city": ciudad, "start_date": desde.isoformat(),
                                             "end_date": hasta.isoformat()}))
    # El server devuelve un texto con instrucciones para un LLM y, en el medio, el JSON con las 168 horas.
    texto = resultado[0]["text"] if isinstance(resultado, list) else str(resultado)
    datos, _ = json.JSONDecoder().raw_decode(texto[texto.index("{"):])
    return datos["weather_data"]


def resumen_pronostico(region: str) -> dict:
    """Temperatura media (promedio de las horas) y lluvia total (suma) de la semana que viene en la ciudad de la
    región. Si el MCP no responde, usa pronostico_clima.csv (plan B) y lo dice."""
    ciudad = CIUDAD_DE_REGION[region]
    desde, hasta = semana_que_viene()
    try:
        horas = _pronostico_mcp(ciudad, desde, hasta)
        temps = [h["temperature_c"] for h in horas if h.get("temperature_c") is not None]
        return {"region": region, "ciudad": ciudad, "desde": desde, "hasta": hasta,
                "temperatura": float(np.mean(temps)), "lluvia": float(sum(h.get("precipitation_mm") or 0 for h in horas)),
                "fuente": f"server MCP de clima (Open-Meteo), {len(horas)} horas en UTC"}
    except Exception as e:
        p = pd.read_csv(RUTA_DATOS / "etapa2" / "pronostico_clima.csv")
        p = p[p["region"] == region]
        return {"region": region, "ciudad": ciudad, "desde": date.fromisoformat(p["fecha"].min()),
                "hasta": date.fromisoformat(p["fecha"].max()),
                "temperatura": float(p["temperatura_media_c"].mean()), "lluvia": float(p["lluvia_mm"].sum()),
                "fuente": f"plan B, pronostico_clima.csv, porque el MCP falló ({type(e).__name__}); "
                          f"es la semana guardada en el archivo, no la que viene"}


def _linea_pronostico(r: dict) -> str:
    return (f"{r['ciudad']} ({r['region']}), semana del {r['desde']:%d/%m/%Y} al {r['hasta']:%d/%m/%Y}: "
            f"temperatura media {_num(r['temperatura'], 1)} °C y lluvia total {_num(r['lluvia'], 1)} mm "
            f"(fuente: {r['fuente']}).")


@tool
def pronostico_semana(region: Region) -> str:
    """Pronóstico del clima de la semana que viene (lunes a domingo) en la ciudad principal de la región,
    resumido en una línea: temperatura media en °C y lluvia total en mm, las mismas unidades que usa el modelo
    de ventas. Ejemplo: region="Cuyo" (Mendoza)."""
    texto = _linea_pronostico(resumen_pronostico(region))
    anotar("MCP de clima: pronóstico de la semana", texto)
    return texto


@tool
def prever_ventas_semana(categoria: Categoria, region: Region) -> str:
    """Cuántas unidades de una categoría se esperan vender la semana que viene en una región: toma el pronóstico
    del clima (MCP) y el último precio del cobre conocido, y se los pasa al modelo de ventas. La respuesta dice
    qué semana es, el clima pronosticado y el supuesto del cobre.
    Ejemplo: categoria="Aires acondicionados", region="Cuyo"."""
    m, r = _modelo_ventas(), resumen_pronostico(region)
    u = _unidades_semana(categoria, region, r["temperatura"], r["lluvia"], m["cobre_ultimo"])
    texto = (f"{categoria} en {region}: {_num(u)} unidades esperadas la semana del {r['desde']:%d/%m/%Y} al "
             f"{r['hasta']:%d/%m/%Y} (±{_num(m['metricas'][m['tipo']]['mae'], 1)} de error medio del modelo).\n"
             f"Pronóstico: {_linea_pronostico(r)}\n"
             f"Supuesto: precio del cobre {_num(m['cobre_ultimo'])} USD/t, el último conocido "
             f"(semana del {m['semana_cobre_ultimo']}); no hay pronóstico del cobre.")
    anotar("Previsión de ventas de la semana", texto)
    return texto


# --------------------------------------------------------------------------
# Prueba por terminal: cada tool se prueba sola con .invoke({...}) antes de dársela a un
# agente. No usa el LLM (no gasta tokens). Los valores esperados están en CLAUDE.md.
#     python tools.py
# --------------------------------------------------------------------------

if __name__ == "__main__":
    pruebas = [
        (buscar_politicas_rrhh, {"consulta": "días de trabajo remoto"}),
        (buscar_politicas_rrhh, {"consulta": "reintegro de internet"}),
        (interpretar_modelo_renuncia, {"top_n": 5}),
        (predecir_renuncia, {"id_empleado": 1024}),
        (simular_escenario_renuncia, {"variable": "horas_extra_mes", "cambio": 0, "modo": "suma"}),
        (simular_escenario_renuncia, {"variable": "sueldo_bruto", "cambio": 10, "modo": "porcentaje"}),
        (simular_escenario_renuncia, {"variable": "horas_extra_mes", "cambio": 10, "modo": "suma"}),
        (simular_escenario_renuncia, {"variable": "sueldo_vs_mercado_pct", "cambio": 10, "modo": "suma",
                                      "filtro_variable": "sueldo_vs_mercado_pct", "filtro_operador": "<",
                                      "filtro_valor": 0, "tope": 0}),
        (interpretar_modelo_ventas, {"categoria": None}),
        (simular_escenario_ventas, {"variable": "temperatura_media_c", "cambio": 0, "modo": "suma"}),
        (simular_escenario_ventas, {"variable": "precio_cobre_usd_ton", "cambio": 20, "modo": "porcentaje",
                                    "categorias": ["Electro", "Aires acondicionados"]}),
        (pronostico_semana, {"region": "Cuyo"}),
        (prever_ventas_semana, {"categoria": "Aires acondicionados", "region": "Cuyo"}),
    ]
    for herramienta, argumentos in pruebas:
        resultado = herramienta.invoke(argumentos)
        if herramienta is buscar_politicas_rrhh:   # el texto entero es largo: solo qué secciones trajo
            resultado = "Secciones: " + ", ".join(l for l in resultado.splitlines() if l.startswith("["))
        print(f"\n### {herramienta.name}({argumentos})\n{resultado}")
