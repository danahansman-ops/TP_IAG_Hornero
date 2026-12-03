"""
probar_mcp.py: qué ofrece el server MCP de clima. Igual que ejemplo_mcp.py (Clase 4), con otra configuración.

    python probar_mcp.py

Como en la notebook, pero en un .py: cada llamada asíncrona va envuelta en asyncio.run(...), y las tools MCP
se llaman con ainvoke (son solo asíncronas). No usa el LLM.
"""

import asyncio
import json
import sys

from langchain_mcp_adapters.client import MultiServerMCPClient

# El server corre como un proceso local (transport stdio): lo lanza el propio cliente con el Python del venv
cliente_mcp = MultiServerMCPClient({
    "clima": {"command": sys.executable, "args": ["-m", "mcp_weather_server"], "transport": "stdio"},
})

# tools/list del protocolo MCP
tools_mcp = asyncio.run(cliente_mcp.get_tools())

print("Tools del server de clima:")
for t in tools_mcp:
    # nombre, descripción y parámetros: es todo lo que ve el LLM
    print(f"- {t.name}: parámetros {list(t.args)}")

# El host elige qué tools del server usa (mínimo privilegio): solo la del pronóstico por rango de fechas
tool_rango = next(t for t in tools_mcp if t.name == "get_weather_byDateTimeRange")
resultado = asyncio.run(tool_rango.ainvoke({"city": "Mendoza", "start_date": "2026-12-07", "end_date": "2026-12-07"}))

# Lo que devuelve: un texto con instrucciones para un LLM y, en el medio, el JSON con los datos hora por hora
texto = resultado[0]["text"]
datos, _ = json.JSONDecoder().raw_decode(texto[texto.index("{"):])
print(f"\nDevuelve {len(texto):,} caracteres para un día; adentro, {len(datos['weather_data'])} horas con:")
print(list(datos["weather_data"][0]))
