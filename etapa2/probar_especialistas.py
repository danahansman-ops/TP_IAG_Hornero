"""
probar_especialistas.py: llama a cada especialista directo, sin el orquestador (paso 6 de la guía del grupo).

    python probar_especialistas.py            # todas (unos 40.000 tokens de Groq)
    python probar_especialistas.py 2 7        # solo las consultas 2 y 7
    python probar_especialistas.py otra       # una pregunta de la otra área: tiene que decir que no le corresponde

Imprime la respuesta, qué tools usó y cuántas llamadas y tokens gastó cada una.
"""

import sys

import tools  # noqa: F401  (primero: carga LightGBM antes que torch, ver tools.py)
from especialistas import especialista_rrhh, especialista_supply, preguntar_especialista
from marketing import contador_uso

CONSULTAS = {
    "2": ("RRHH", "¿Cuántos días por semana puedo trabajar remoto y cómo pido el reintegro de internet?"),
    "3": ("RRHH", "¿Qué área tiene la mayor tasa de renuncia? ¿Y qué centro?"),
    "4": ("RRHH", "¿Qué factores explican más las renuncias? ¿Cuántos empleados en riesgo dejarían de estarlo "
                  "si acercamos los sueldos 10 puntos al mercado?"),
    "5": ("Supply", "¿Qué categoría vendió más unidades en 2025 y en qué región?"),
    "6": ("Supply", "Si el precio del cobre sube 20%, ¿cuánto caerían las ventas de Electro y de Aires acondicionados?"),
    "7": ("Supply", "¿Cuántos aires acondicionados esperamos vender la semana que viene en Cuyo según el pronóstico?"),
    "otra": ("RRHH", "¿Qué categoría vendió más unidades en 2025?"),
}
AGENTES = {"RRHH": especialista_rrhh, "Supply": especialista_supply}

if __name__ == "__main__":
    for clave in sys.argv[1:] or list(CONSULTAS):
        area, pregunta = CONSULTAS[clave]
        contador_uso.reiniciar()
        tools.PASOS.clear()
        respuesta = preguntar_especialista(AGENTES[area], area, pregunta)
        print(f"\n{'=' * 80}\n[{clave}] {area}: {pregunta}\n{'-' * 80}\n{respuesta}\n")
        print(tools.PASOS[-1]["contenido"])
        print(f"({contador_uso.llamadas} llamadas al LLM, {contador_uso.entrada + contador_uso.salida} tokens)")
