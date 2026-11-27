"""CLI meeting-recall.

  python mr.py add <файл> [--title ...] [--speakers N] [--lang ru] [--vocab "термины"] [--wait]
  python mr.py list
  python mr.py status <id>
  python mr.py process <id> [--from audio|transcribe|diarize|merge|frames]
  python mr.py transcript <id>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from meeting_recall import api, pipeline, store  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(prog="mr")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("path")
    a.add_argument("--title", default="")
    a.add_argument("--speakers", type=int, default=0)
    a.add_argument("--lang", default="ru")
    a.add_argument("--vocab", default="")
    a.add_argument("--wait", action="store_true", help="обработать в этом процессе, а не в фоне")
    sub.add_parser("list")
    sub.add_parser("mcp-config", help="показать JSON для подключения MCP-сервера")
    s = sub.add_parser("status")
    s.add_argument("id")
    p = sub.add_parser("process")
    p.add_argument("id")
    p.add_argument("--from", dest="from_stage", choices=store.STAGES)
    t = sub.add_parser("transcript")
    t.add_argument("id")
    args = ap.parse_args()

    if args.cmd == "add":
        meta = api.add_meeting(args.path, args.title, args.speakers, args.lang, args.vocab, start=not args.wait)
        print(meta["id"])
        if args.wait and not meta.get("already_exists"):
            pipeline.run(meta["id"])
    elif args.cmd == "mcp-config":
        server = {"command": sys.executable, "args": [str(store.ROOT / "server.py")]}
        print(json.dumps({"mcpServers": {"meeting-recall": server}}, indent=2))
    elif args.cmd == "list":
        print(api.meetings_table())
    elif args.cmd == "status":
        print(api.status_text(args.id))
    elif args.cmd == "process":
        pipeline.run(args.id, args.from_stage)
    elif args.cmd == "transcript":
        print(store.render_transcript_md(args.id).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
