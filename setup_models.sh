#!/usr/bin/env bash
set -euo pipefail

ollama pull nomic-embed-text
ollama pull qwen2.5:3b

echo "Done. Start Ollama if it is not already running:"
echo "  ollama serve"
