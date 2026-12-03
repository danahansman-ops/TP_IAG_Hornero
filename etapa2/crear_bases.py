"""
crear_bases.py: arma las dos bases SQLite que usan los agentes SQL. Se corre una vez, antes de la app.

    python crear_bases.py

- bases/empleados.db con la tabla empleados (de datos/etapa2/empleados.csv)
- bases/ventas.db con la tabla ventas (de datos/etapa2/ventas.csv)

Es el mismo código de la Clase 4: df.to_sql con una conexión de escritura que se usa solo para crear la tabla.
Son dos bases separadas para que cada área vea solo lo suyo; los agentes las abren en solo lectura
(especialistas.py).
"""

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

CARPETA = Path(__file__).parent
DATOS = CARPETA / "datos" / "etapa2"
BASES = CARPETA / "bases"

TABLAS = {"empleados": "empleados.csv", "ventas": "ventas.csv"}


def crear_bases():
    BASES.mkdir(exist_ok=True)
    for tabla, archivo in TABLAS.items():
        df = pd.read_csv(DATOS / archivo)
        # Conexión con permisos de escritura: solo la usamos nosotros para crear la tabla
        engine_escritura = create_engine(f"sqlite:///{BASES / f'{tabla}.db'}")
        # index=False no guarda el índice de pandas como columna; if_exists="replace" recrea la tabla si se vuelve a correr
        df.to_sql(tabla, engine_escritura, index=False, if_exists="replace")
        engine_escritura.dispose()
        print(f"bases/{tabla}.db: tabla {tabla} con {len(df)} filas y {len(df.columns)} columnas")


if __name__ == "__main__":
    crear_bases()
