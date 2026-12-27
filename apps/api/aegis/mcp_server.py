"""Standalone MCP server over stdio (JSON-RPC lines). Run: python -m aegis.mcp_server"""
import asyncio
import json
import sys

from .agents import MCPServer, Tool, ToolRegistry


async def main():
    registry = ToolRegistry()
    registry.register(Tool("search_knowledge", "Search tenant knowledge base", lambda q: {"echo": q}))
    server = MCPServer(registry)
    for line in sys.stdin:
        if line.strip():
            print(json.dumps(await server.handle(json.loads(line))), flush=True)
if __name__ == "__main__":
    asyncio.run(main())
