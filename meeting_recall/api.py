"""Операции над встречами — общие для MCP-сервера и CLI."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import store
from .store import (MEETINGS, ROOT, fmt_tc, load_meta, meeting_dir, parse_tc, read_json, render_line,
                    speaker_name, speakers_summary, tool_path, update_meta)

STATUS_RU = {"queued": "в очереди", "processing": "обрабатывается", "done": "готово", "error": "ошибка"}


def add_meeting(path: str, title: str = "", num_speakers: int = 0, language: str = "ru",
                vocabulary: str = "", start: bool = True) -> dict:
    src = Path(os.path.expanduser(path.strip().strip("'\""))).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Файл не найден: {src}")
    for m in store.list_meetings():
        if m.get("source") == str(src) and m.get("status") != "error":
            return m | {"already_exists": True}
    recorded = store.guess_recorded_at(src)
    mid = store.new_meeting_id(recorded, title)
    meta = {
        "id": mid,
        "title": title or src.stem,
        "source": str(src),
        "recorded_at": recorded.isoformat(timespec="minutes"),
        "added_at": datetime.now().isoformat(timespec="seconds"),
        "language": language or None,
        "num_speakers": int(num_speakers or 0),
        "vocabulary": vocabulary,
        "status": "queued",
        "stage": "в очереди",
        "speaker_names": {},
    }
    store.save_meta(mid, meta)
    if start:
        spawn(mid)
    return meta


def spawn(mid: str, from_stage: str | None = None) -> None:
    """Запускает обработку отдельным процессом, чтобы не держать MCP-запрос."""
    d = meeting_dir(mid)
    cmd = [sys.executable, str(ROOT / "mr.py"), "process", mid]
    if from_stage:
        cmd += ["--from", from_stage]
    env = dict(os.environ)
    env.update(PYTHONIOENCODING="utf-8", MR_MEETINGS_DIR=str(MEETINGS), MR_MODELS_DIR=str(store.MODELS))
    options = ({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt"
               else {"start_new_session": True})
    with open(d / "process.log", "a", encoding="utf-8") as logf:
        logf.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(cmd[2:])}\n")
        logf.flush()
        update_meta(mid, status="queued", stage="в очереди", error=None)
        try:
            subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, env=env, **options)
        except OSError as exc:
            update_meta(mid, status="error", error=str(exc))
            raise


def reprocess(mid: str, from_stage: str = "diarize", num_speakers: int | None = None,
              vocabulary: str | None = None, language: str | None = None) -> str:
    if from_stage not in store.STAGES:
        raise ValueError(f"Этап должен быть одним из: {', '.join(store.STAGES)}")
    fields = {}
    if num_speakers is not None:
        fields["num_speakers"] = int(num_speakers)
    if vocabulary is not None:
        fields["vocabulary"] = vocabulary
    if language is not None:
        fields["language"] = language or None
    if fields:
        update_meta(mid, **fields)
    if from_stage == "diarize":
        update_meta(mid, speaker_names={})  # номера спикеров после переразметки поменяются
    spawn(mid, from_stage)
    return f"Перезапущено с этапа «{from_stage}». Проверяйте meeting_status."


# ---------- чтение ----------

def status_text(mid: str) -> str:
    m = load_meta(mid)
    lines = [
        f"{m['id']} — {m.get('title')}",
        f"Статус: {STATUS_RU.get(m.get('status'), m.get('status'))} ({m.get('stage', '')})",
        f"Источник: {m.get('source')}" + ("" if Path(m.get('source', '')).exists() else " — ФАЙЛ НЕДОСТУПЕН, кадры только из сохранённых"),
        f"Запись: {m.get('recorded_at', '').replace('T', ' ')}, длительность {fmt_tc(m.get('duration') or 0)}"
        + (f", видео {m['video_size']}" if m.get("video_size") else ", без видео"),
    ]
    if m.get("status") == "processing" and m.get("started_at"):
        lines.append(f"Идёт {fmt_tc(time.time() - m['started_at'])}")
    if m.get("error"):
        lines.append(f"Ошибка: {m['error']} (лог: {meeting_dir(mid) / 'process.log'})")
    if m.get("speaker_stats"):
        lines.append(f"Спикеры: {speakers_summary(m)}")
    if m.get("utterances") is not None:
        lines.append(f"Реплик: {m['utterances']}, кадров экрана: {m.get('frames', 0)}")
    if m.get("timings"):
        lines.append("Время этапов: " + ", ".join(f"{k} {fmt_tc(v)}" for k, v in m["timings"].items()))
    notes = sorted((meeting_dir(mid) / "notes").glob("*.md")) if (meeting_dir(mid) / "notes").exists() else []
    if notes:
        lines.append("Заметки: " + ", ".join(p.stem for p in notes))
    lines.append(f"Файл транскрипта: {meeting_dir(mid) / 'transcript.md'}")
    return "\n".join(lines)


def meetings_table() -> str:
    ms = store.list_meetings()
    if not ms:
        return "Встреч пока нет. Добавьте запись через add_meeting(path=...)."
    rows = ["| id | название | дата | длительность | статус | спикеров |", "|---|---|---|---|---|---|"]
    for m in ms:
        rows.append(
            f"| {m['id']} | {m.get('title', '')} | {m.get('recorded_at', '').replace('T', ' ')} | "
            f"{fmt_tc(m.get('duration') or 0)} | {STATUS_RU.get(m.get('status'), m.get('status'))} | "
            f"{len(m.get('speaker_stats') or {}) or '—'} |"
        )
    return "\n".join(rows)


def _utterances(mid: str) -> list[dict]:
    utts = read_json(mid, "transcript.json")
    if utts is None:
        m = load_meta(mid)
        raise RuntimeError(f"Транскрипт ещё не готов: {STATUS_RU.get(m.get('status'), m.get('status'))}, {m.get('stage')}")
    return utts


def transcript(mid: str, start=None, end=None, speaker: str = "", offset: int = 0, limit_chars: int = 40000) -> str:
    meta = load_meta(mid)
    utts = _utterances(mid)
    t0, t1 = parse_tc(start), parse_tc(end)
    sel = [u for u in utts if (t0 is None or u["end"] >= t0) and (t1 is None or u["start"] <= t1)]
    if speaker:
        sid = store.resolve_speaker(meta, speaker)
        sel = [u for u in sel if u["speaker"] == sid]
    head = [
        f"# {meta.get('title')} ({mid})",
        f"Спикеры: {speakers_summary(meta)}",
        f"Реплик в выборке: {len(sel)}" + (f", показ с {offset}" if offset else ""),
        "",
    ]
    out, size, i = [], 0, offset
    while i < len(sel):
        line = render_line(meta, sel[i])
        if size + len(line) > limit_chars and out:
            break
        out.append(line)
        size += len(line) + 1
        i += 1
    tail = [] if i >= len(sel) else ["", f"… продолжение: тот же запрос с offset={i} (осталось реплик: {len(sel) - i})"]
    return "\n".join(head + out + tail)


def search(mid: str, query: str, context: int = 1, limit: int = 30) -> str:
    meta = load_meta(mid)
    utts = _utterances(mid)
    stems = store.query_stems(query)
    if not stems:
        raise ValueError("Пустой запрос")
    norm = [store.normalize(u["text"]) for u in utts]
    hits = [i for i, t in enumerate(norm) if all(s in t for s in stems)]
    if not hits:  # мягкий режим: хотя бы половина слов
        need = max(1, len(stems) // 2)
        hits = [i for i, t in enumerate(norm) if sum(s in t for s in stems) >= need]
    if not hits:
        return f"«{query}» не найдено."
    blocks, shown = [], set()
    for i in hits[:limit]:
        rng = [k for k in range(max(0, i - context), min(len(utts), i + context + 1)) if k not in shown]
        if not rng:
            continue
        shown.update(rng)
        blocks.append("\n".join(("» " if k == i else "  ") + render_line(meta, utts[k]) for k in rng))
    more = f"\n\n(показано {min(len(hits), limit)} из {len(hits)})" if len(hits) > limit else ""
    return f"Найдено реплик: {len(hits)}\n\n" + "\n\n".join(blocks) + more


def frames_list(mid: str, start=None, end=None) -> str:
    meta = load_meta(mid)
    frames = read_json(mid, "frames.json")
    if frames is None:
        return "Кадры ещё не готовы или видео нет."
    t0, t1 = parse_tc(start), parse_tc(end)
    utts = read_json(mid, "transcript.json", []) or []
    lines = [f"Кадров (смены экрана): {len(frames)}. Открыть: get_frame(meeting_id, at=<тайм-код>)."]
    for fr in frames:
        if (t0 is not None and fr["t"] < t0) or (t1 is not None and fr["t"] > t1):
            continue
        near = next((u for u in utts if u["start"] <= fr["t"] + 2 and u["end"] >= fr["t"] - 2), None)
        said = f" — {speaker_name(meta, near['speaker'])}: {near['text'][:120]}" if near else ""
        lines.append(f"[{fmt_tc(fr['t'])}]{said}")
    return "\n".join(lines)


def _parse_crop(crop: str) -> tuple[float, float, float, float] | None:
    if not crop or not crop.strip():
        return None
    try:
        x, y, w, h = (float(v) for v in re.split(r"[,\s]+", crop.strip()))
    except ValueError:
        raise ValueError("crop: четыре доли кадра «x,y,ширина,высота», например «0.2,0.15,0.6,0.7»")
    x, y = min(max(x, 0.0), 0.95), min(max(y, 0.0), 0.95)
    w, h = min(max(w, 0.05), 1.0 - x), min(max(h, 0.05), 1.0 - y)
    return x, y, w, h


def frame_bytes(mid: str, at, max_width: int = 1600, crop: str = "") -> tuple[bytes, float, str]:
    """JPEG кадра на момент `at`: из исходного видео, а если его нет — ближайший сохранённый.
    crop — увеличить область кадра (доли x,y,ширина,высота), например окно с демонстрацией экрана."""
    meta = load_meta(mid)
    t = parse_tc(at) or 0.0
    box = _parse_crop(crop)
    vf = f"scale='min({max_width},iw)':-2"
    if box:
        x, y, w, h = box
        vf = f"crop=trunc(iw*{w}/2)*2:trunc(ih*{h}/2)*2:iw*{x}:ih*{y}," + vf
    src = Path(meta.get("source", ""))
    if meta.get("has_video") and src.exists():
        inp, kind = ["-ss", f"{t:.2f}", "-i", str(src)], "кадр из видео"
    else:
        frames = read_json(mid, "frames.json") or []
        if not frames:
            raise RuntimeError("Видео недоступно и сохранённых кадров нет")
        fr = ([f for f in frames if f["t"] <= t + 0.5] or frames[:1])[-1]
        t = fr["t"]
        inp = ["-i", str(meeting_dir(mid) / "frames" / fr["file"])]
        kind = "сохранённый кадр (последняя смена экрана до этого момента; исходное видео недоступно)"
    cmd = [tool_path("ffmpeg"), "-hide_banner", "-loglevel", "error", *inp, "-frames:v", "1", "-vf", vf,
           "-q:v", "3", "-f", "image2pipe", "-vcodec", "mjpeg", "-"]
    data = subprocess.run(cmd, capture_output=True, check=True).stdout
    if not data:
        raise RuntimeError(f"Не удалось получить кадр на {fmt_tc(t)}")
    return data, t, kind + (f", область {crop}" if box else "")


def rename_speakers(mid: str, names: dict[str, str]) -> str:
    meta = load_meta(mid)
    current = dict(meta.get("speaker_names") or {})
    unknown = []
    for label, name in names.items():
        sid = store.resolve_speaker(meta, label)
        if not sid:
            unknown.append(label)
            continue
        current[sid] = name.strip()
    meta = update_meta(mid, speaker_names=current)
    store.render_transcript_md(mid)
    msg = f"Спикеры: {speakers_summary(meta)}"
    return msg + (f"\nНе распознаны: {', '.join(unknown)}" if unknown else "")


def save_note(mid: str, name: str, content: str) -> str:
    d = meeting_dir(mid) / "notes"
    d.mkdir(exist_ok=True)
    fname = (store.slugify(name, 60) or "note") + ".md"
    p = d / fname
    p.write_text(content, encoding="utf-8")
    return str(p)


def get_note(mid: str, name: str) -> str:
    d = meeting_dir(mid) / "notes"
    for cand in (d / name, d / f"{name}.md", d / f"{store.slugify(name, 60)}.md"):
        if cand.is_file():
            return cand.read_text(encoding="utf-8")
    have = ", ".join(p.stem for p in d.glob("*.md")) if d.exists() else "нет"
    raise FileNotFoundError(f"Заметка {name!r} не найдена. Есть: {have}")
