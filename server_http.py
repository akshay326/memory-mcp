#!/usr/bin/env python3
"""Memory MCP server — FastMCP HTTP transport for Seer integration."""
import argparse
import json

from fastmcp import FastMCP
from mem0 import Memory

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
mcp = FastMCP("memory-server")


@mcp.tool()
def remember(text: str) -> str:
    """Save something to long-term memory."""
    result = memory.add(text, user_id=USER_ID)
    return f"Stored: {json.dumps(result)}"


@mcp.tool()
def recall(query: str) -> str:
    """Search memories semantically."""
    results = memory.search(query, user_id=USER_ID, limit=10)
    items = (results or {}).get("results", [])
    if not items:
        return "No relevant memories found."
    lines = [f"- [{r['id']}] {r['memory']} (score: {r.get('score', 0):.3f})" for r in items]
    return "\n".join(lines)


@mcp.tool()
def list_memories() -> str:
    """List all stored memories."""
    all_mems = memory.get_all(user_id=USER_ID)
    items = (all_mems or {}).get("results", [])
    if not items:
        return "No memories stored yet."
    lines = [f"- [{m['id']}] {m['memory']}" for m in items]
    return "\n".join(lines)


@mcp.tool()
def forget(memory_id: str) -> str:
    """Delete a specific memory by its ID."""
    memory.delete(memory_id)
    return f"Deleted {memory_id}"


@mcp.tool()
def export_memories() -> str:
    """Export all memories as JSON for backup/migration."""
    all_mems = memory.get_all(user_id=USER_ID)
    return json.dumps(all_mems, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8484)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--transport", choices=["http", "sse", "stdio"], default="http")
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        app = mcp.http_app(transport="streamable-http", stateless_http=True, json_response=True)
        import uvicorn
        uvicorn.run(app, host=args.host, port=args.port)
