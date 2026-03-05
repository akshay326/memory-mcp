#!/usr/bin/env python3
"""Memory MCP server — mem0 + Ollama + Qdrant, fully local."""
import asyncio
import json
from mem0 import Memory
import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

USER_ID = "akshay"

CONFIG = {
    "llm": {
        "provider": "ollama",
        "config": {"model": "llama3.2:3b", "ollama_base_url": "http://localhost:11434"},
    },
    "embedder": {
        "provider": "ollama",
        "config": {"model": "nomic-embed-text", "ollama_base_url": "http://localhost:11434"},
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": "akshay_memories",
            "host": "localhost",
            "port": 6333,
            "on_disk": True,
            "embedding_model_dims": 768,
        },
    },
    "version": "v1.1",
}

memory = Memory.from_config(CONFIG)
server = Server("memory-server")


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="remember",
            description="Save something to long-term memory. Use when the user shares personal context, preferences, or anything worth retaining across sessions.",
            inputSchema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        ),
        types.Tool(
            name="recall",
            description="Search memories semantically. Use at the start of conversations or when context might be relevant.",
            inputSchema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        ),
        types.Tool(
            name="list_memories",
            description="List all stored memories.",
            inputSchema={"type": "object", "properties": {}},
        ),
        types.Tool(
            name="forget",
            description="Delete a specific memory by its ID.",
            inputSchema={"type": "object", "properties": {"memory_id": {"type": "string"}}, "required": ["memory_id"]},
        ),
        types.Tool(
            name="export_memories",
            description="Export all memories as JSON for backup/migration.",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    if name == "remember":
        result = memory.add(arguments["text"], user_id=USER_ID)
        return [types.TextContent(type="text", text=f"Stored: {json.dumps(result)}")]
    if name == "recall":
        results = memory.search(arguments["query"], user_id=USER_ID, limit=10)
        items = (results or {}).get("results", [])
        if not items:
            return [types.TextContent(type="text", text="No relevant memories found.")]
        lines = [f"- [{r['id']}] {r['memory']} (score: {r.get('score', 0):.3f})" for r in items]
        return [types.TextContent(type="text", text="\n".join(lines))]
    if name == "list_memories":
        all_mems = memory.get_all(user_id=USER_ID)
        items = (all_mems or {}).get("results", [])
        if not items:
            return [types.TextContent(type="text", text="No memories stored yet.")]
        lines = [f"- [{m['id']}] {m['memory']}" for m in items]
        return [types.TextContent(type="text", text="\n".join(lines))]
    if name == "forget":
        memory.delete(arguments["memory_id"])
        return [types.TextContent(type="text", text=f"Deleted {arguments['memory_id']}")]
    if name == "export_memories":
        all_mems = memory.get_all(user_id=USER_ID)
        return [types.TextContent(type="text", text=json.dumps(all_mems, indent=2))]
    return [types.TextContent(type="text", text=f"Unknown tool: {name}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
