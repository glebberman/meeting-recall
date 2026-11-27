"""Точка входа MCP-сервера: .venv/bin/python server.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from meeting_recall.server import main  # noqa: E402

main()
