#!/usr/bin/env python3
"""Import memories from a markdown file.
Usage: uv run import_markdown.py memories.md [--dry-run]
"""
import re, sys, time
from pathlib import Path
from mem0 import Memory

USER_ID = "akshay"
CONFIG = {
    "llm": {"provider": "ollama", "config": {"model": "llama3.2:3b", "ollama_base_url": "http://localhost:11434"}},
    "embedder": {"provider": "ollama", "config": {"model": "nomic-embed-text", "ollama_base_url": "http://localhost:11434"}},
    "vector_store": {"provider": "qdrant", "config": {"collection_name": "akshay_memories", "host": "localhost", "port": 6333, "on_disk": True, "embedding_model_dims": 768}},
    "version": "v1.1",
}

def parse_chunks(filepath):
    text = Path(filepath).read_text(encoding="utf-8")
    sections = re.split(r"\n(?=#{1,3} )", text)
    chunks = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        if len(section) > 800:
            for p in re.split(r"\n{2,}", section):
                p = p.strip()
                if len(p) > 30:
                    chunks.append(p)
        elif len(section) > 30:
            chunks.append(section)
    return chunks

def main():
    dry_run = "--dry-run" in sys.argv
    filepath = next((a for a in sys.argv[1:] if not a.startswith("--")), None)
    if not filepath:
        print("Usage: uv run import_markdown.py <file.md> [--dry-run]")
        sys.exit(1)
    chunks = parse_chunks(filepath)
    print(f"Found {len(chunks)} chunks {'(DRY RUN)' if dry_run else ''}\n")
    if dry_run:
        for i, c in enumerate(chunks):
            print(f"[{i+1}] {c[:120]}{'...' if len(c) > 120 else ''}\n")
        return
    m = Memory.from_config(CONFIG)
    ok = failed = 0
    for i, chunk in enumerate(chunks):
        try:
            m.add(chunk, user_id=USER_ID)
            print(f"[{i+1}/{len(chunks)}] ✓")
            ok += 1
            time.sleep(0.5)
        except Exception as e:
            print(f"[{i+1}/{len(chunks)}] ✗ {e}")
            failed += 1
    print(f"\nDone — {ok} imported, {failed} failed")

if __name__ == "__main__":
    main()
