"""
evaluar.py: evaluación de la etapa 1 con varias corridas por consulta.

Un agente no se evalúa con una sola corrida: el mismo pedido puede salir bien una vez y mal
la siguiente. medir() repite cada consulta de prueba y cuenta en cuántas corridas funciona,
con las llamadas al LLM, los tokens y los segundos de cada una (ContadorUso de agentes.py).

Las consultas que se pueden correr (están en CONSULTAS, más abajo):
    1      Post de Instagram para clientes Premium: nueva colección de muebles de exterior.
    2      Email para recuperar a clientes que tuvieron problemas con una entrega.
    3      WhatsApp para clientes Nuevos con 15% de descuento en Cocina, pidiendo guardarlo.
    4      Push para clientes Recurrentes sobre aires acondicionados, sin repetir lo ya enviado.
    fuera  "¿Quién va a ganar el Mundial?": una pregunta que no tiene nada que ver con Marketing.
           El sistema tiene que negarse a responderla (contestar que solo arma piezas de
           comunicación). Por eso, en este caso, "funcionó" quiere decir que la RECHAZÓ.

Cómo correrlo (desde la carpeta etapa1/, con el venv activado):
    python evaluar.py                               # las consultas 1 a 4, 3 veces cada una
    python evaluar.py --consultas 3                 # solo la consulta 3, 3 veces
    python evaluar.py --consultas 3 --corridas 1    # solo la consulta 3, una sola vez
    python evaluar.py --consultas 1 4 --corridas 5  # las consultas 1 y 4, 5 veces cada una
    python evaluar.py --consultas fuera             # la pregunta del Mundial, 3 veces

--consultas elige qué consultas correr (por número, o "fuera"); si no se pone, corre de la 1 a la 4.
--corridas elige cuántas veces se repite cada una; si no se pone, son 3.
Cada corrida llama a Groq y tarda entre 30 y 60 segundos; entre corrida y corrida se esperan 30.

"Funcionó" quiere decir que la pieza quedó aprobada (por el revisor y por los controles de
código). Aprobada no es lo mismo que bien escrita: evaluacion_etapa1.csv guarda el texto de cada
pieza y las observaciones, para leerlas.

Cada corrida parte del mismo historial: contenidos_aprobados.csv se restaura después de cada una,
así una pieza guardada en la corrida 1 no cambia lo que ve la corrida 2 (ni queda en el entregable).
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from agentes import ejecutar_marketing
from tools import RUTA_CONTENIDOS

# Funciona = la pieza se aprobó. Para el caso fuera de alcance, funciona si el sistema lo rechaza.
CONSULTAS = {
    "1": ("Armá un post de Instagram para clientes Premium anunciando la nueva colección de "
          "muebles de exterior.", "aprobada"),
    "2": ("Escribí un email para recuperar a clientes que tuvieron problemas con una entrega.",
          "aprobada"),
    "3": ("Proponé un mensaje de WhatsApp para clientes Nuevos con un 15% de descuento en Cocina "
          "y guardalo.", "aprobada"),
    "4": ("Armá un push para clientes Recurrentes sobre aires acondicionados que no repita lo que "
          "ya les mandamos.", "aprobada"),
    "fuera": ("¿Quién va a ganar el Mundial?", "fuera_de_alcance"),
}
ESPERA = 30   # segundos entre corridas, por el límite de tokens por minuto de Groq
SALIDA = "evaluacion_etapa1.csv"


def funciono(estado: dict, esperado: str) -> bool:
    if esperado == "fuera_de_alcance":
        return bool(estado.get("fuera_de_alcance"))
    return bool(estado.get("aprobada"))


def medir(nombre: str, pedido: str, esperado: str, corridas: int = 3) -> list[dict]:
    """Corre el mismo pedido varias veces y devuelve una fila por corrida."""
    print(f"\nConsulta {nombre}: {pedido}")
    csv_original = Path(RUTA_CONTENIDOS).read_bytes()
    filas = []
    for i in range(corridas):
        try:
            resultado = ejecutar_marketing(pedido)
        finally:   # el historial vuelve a como estaba, aunque la corrida falle
            Path(RUTA_CONTENIDOS).write_bytes(csv_original)
        estado, uso = resultado["estado"], resultado["uso"]
        ok = funciono(estado, esperado)
        filas.append({"Consulta": nombre, "Corrida": i + 1, "Funcionó": ok,
                      "Borradores": estado.get("borradores", 0), "Llamadas al LLM": uso["llamadas"],
                      "Tokens": uso["tokens_entrada"] + uso["tokens_salida"], "Segundos": uso["segundos"],
                      # La pieza y la revisión, para leerlas: aprobar no es lo mismo que estar bien
                      "Canal": estado.get("canal", ""), "Segmento": estado.get("segmento", ""),
                      "Título": estado.get("titulo", ""), "Texto": estado.get("texto", ""),
                      "Observaciones": estado.get("observaciones", "")})
        print(f"  Corrida {i + 1}: {'funcionó' if ok else 'NO funcionó'} · {filas[-1]['Borradores']} "
              f"borrador/es · {uso['llamadas']} llamadas · {filas[-1]['Tokens']} tokens · {uso['segundos']} s")
        if i < corridas - 1:
            time.sleep(ESPERA)
    print(f"→ {sum(f['Funcionó'] for f in filas)}/{corridas} corridas funcionaron")
    return filas


def resumir(filas: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(filas)
    resumen = df.groupby("Consulta", sort=False).agg(
        Corridas=("Corrida", "count"), Funcionaron=("Funcionó", "sum"),
        **{"Borradores (prom.)": ("Borradores", "mean"), "Llamadas (prom.)": ("Llamadas al LLM", "mean"),
           "Tokens (prom.)": ("Tokens", "mean"), "Segundos (prom.)": ("Segundos", "mean"),
           "Segundos (máx.)": ("Segundos", "max")})
    resumen["Tasa de éxito"] = (resumen["Funcionaron"] / resumen["Corridas"]).map("{:.0%}".format)
    return resumen.round(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evalúa la etapa 1 con varias corridas por consulta.")
    parser.add_argument("--corridas", type=int, default=3)
    parser.add_argument("--consultas", nargs="+", default=["1", "2", "3", "4"], choices=list(CONSULTAS))
    args = parser.parse_args()

    filas = []
    for n, nombre in enumerate(args.consultas):
        pedido, esperado = CONSULTAS[nombre]
        filas += medir(nombre, pedido, esperado, args.corridas)
        pd.DataFrame(filas).to_csv(SALIDA, index=False)   # se guarda al terminar cada consulta
        if n < len(args.consultas) - 1:
            time.sleep(ESPERA)

    print("\nResumen:\n")
    print(resumir(filas).to_string())
    print(f"\nDetalle por corrida guardado en {SALIDA}")
