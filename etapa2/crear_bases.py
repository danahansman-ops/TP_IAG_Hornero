"""
crear_bases.py: arma las dos bases SQLite que usan los agentes SQL. Se corre una vez, antes de la app.

    python crear_bases.py

- bases/empleados.db con la tabla empleados (de datos/etapa2/empleados.csv)
- bases/ventas.db con la tabla ventas (de datos/etapa2/ventas.csv)

Son dos bases separadas para que cada área vea solo lo suyo. Esta es la única conexión con permiso de
escritura y se usa solo para crear las tablas; los agentes las abren en solo lectura (especialistas.py).
"""

import sqlite3
from pathlib import Path

import pandas as pd

CARPETA = Path(__file__).parent
DATOS = CARPETA / "datos" / "etapa2"
BASES = CARPETA / "bases"

TABLAS = {"empleados": "empleados.csv", "ventas": "ventas.csv"}


def crear_bases():
    BASES.mkdir(exist_ok=True)
    for tabla, archivo in TABLAS.items():
        df = pd.read_csv(DATOS / archivo)
        with sqlite3.connect(BASES / f"{tabla}.db") as conexion:
            df.to_sql(tabla, conexion, if_exists="replace", index=False)
            filas = conexion.execute(f"SELECT COUNT(*) FROM {tabla}").fetchone()[0]
        print(f"bases/{tabla}.db: tabla {tabla} con {filas} filas y {len(df.columns)} columnas")


if __name__ == "__main__":
    crear_bases()
