"""Проверка MCP-сервера: .venv/bin/python smoke_mcp.py"""
import asyncio
import tempfile
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent


async def main(archive: str) -> None:
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "server.py")],
                                   env={"MR_MEETINGS_DIR": archive, "PYTHONIOENCODING": "utf-8"})
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            print("tools:", ", ".join(t.name for t in tools.tools))
            res = await s.call_tool("list_meetings", {})
            print(res.content[0].text)


with tempfile.TemporaryDirectory() as archive:
    asyncio.run(main(archive))
