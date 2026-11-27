"""Хранилище встреч: пути, метаданные, тайм-коды, рендер транскрипта."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEETINGS = Path(os.environ.get("MR_MEETINGS_DIR", ROOT / "meetings")).expanduser().resolve()
MODELS = Path(os.environ.get("MR_MODELS_DIR", ROOT / "models")).expanduser().resolve()
USE_MLX = sys.platform == "darwin" and platform.machine() == "arm64"
WHISPER_MODEL = os.environ.get("MR_WHISPER_MODEL") or (
    "mlx-community/whisper-large-v3-turbo" if USE_MLX else "dropbox-dash/faster-whisper-large-v3-turbo"
)
EMBEDDING_MODEL = os.environ.get("MR_EMBEDDING_MODEL", "wespeaker_en_voxceleb_resnet34_LM.onnx")

STAGES = ["audio", "transcribe", "diarize", "merge", "frames"]


def tool_path(name: str) -> str:
    found = shutil.which(name)
    if not found and sys.platform == "darwin":
        found = shutil.which(name, path="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin")
    if found:
        return found
    raise RuntimeError(f"{name} не найден в PATH")


# ---------- тайм-коды ----------

def fmt_tc(sec: float) -> str:
    sec = max(0, int(round(sec)))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def parse_tc(value) -> float | None:
    """'1:02:03', '02:03', '123', '123.5' -> секунды. Пустое -> None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    try:
        total = 0.0
        for part in s.split(":"):
            total = total * 60 + float(part)
        return total
    except ValueError:
        raise ValueError(f"Не понял тайм-код {s!r}: нужен формат чч:мм:сс, мм:сс или секунды")


# ---------- идентификаторы ----------

_TRANSLIT = dict(zip(
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r", "s", "t",
     "u", "f", "h", "ts", "ch", "sh", "sch", "", "y", "", "e", "yu", "ya"],
))


def slugify(text: str, max_len: int = 40) -> str:
    out = "".join(_TRANSLIT.get(ch, ch) for ch in text.lower())
    out = re.sub(r"[^a-z0-9]+", "-", out).strip("-")
    return out[:max_len].strip("-")


def guess_recorded_at(path: Path) -> datetime:
    """Время начала записи: из имени файла OBS/Zoom/Телемоста (2026-11-10 16-03-12) или из даты файла."""
    m = re.search(r"(\d{4})[-_.](\d{2})[-_.](\d{2})[ T_-]+(\d{2})[-_.:](\d{2})(?:[-_.:](\d{2}))?", path.name)
    if m:
        y, mo, d, h, mi, s = (int(x) if x else 0 for x in m.groups())
        try:
            return datetime(y, mo, d, h, mi, s)
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime)


def new_meeting_id(recorded_at: datetime, title: str) -> str:
    base = recorded_at.strftime("%Y-%m-%d-%H%M")
    slug = slugify(title)
    mid = f"{base}-{slug}" if slug else base
    candidate, n = mid, 2
    while (MEETINGS / candidate).exists():
        candidate = f"{mid}-{n}"
        n += 1
    return candidate


# ---------- метаданные ----------

def meeting_dir(mid: str) -> Path:
    d = MEETINGS / mid
    if not (d / "meta.json").exists():
        known = ", ".join(m["id"] for m in list_meetings()[:10]) or "нет ни одной"
        raise KeyError(f"Встреча {mid!r} не найдена. Есть: {known}")
    return d


def load_meta(mid: str) -> dict:
    return json.loads((meeting_dir(mid) / "meta.json").read_text(encoding="utf-8"))


def save_meta(mid: str, meta: dict) -> None:
    d = MEETINGS / mid
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(d / "meta.json")


def update_meta(mid: str, **fields) -> dict:
    meta = load_meta(mid)
    meta.update(fields)
    meta["updated_at"] = time.time()
    save_meta(mid, meta)
    return meta


def list_meetings() -> list[dict]:
    out = []
    if MEETINGS.exists():
        for p in MEETINGS.glob("*/meta.json"):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
    out.sort(key=lambda m: m.get("recorded_at", ""), reverse=True)
    return out


def read_json(mid: str, name: str, default=None):
    p = meeting_dir(mid) / name
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(mid: str, name: str, data) -> None:
    p = MEETINGS / mid / name
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(p)


# ---------- спикеры и транскрипт ----------

def speaker_name(meta: dict, sid: str) -> str:
    names = meta.get("speaker_names") or {}
    if sid in names:
        return names[sid]
    if sid.startswith("S") and sid[1:].isdigit():
        return f"Спикер {sid[1:]}"
    return sid or "?"


def resolve_speaker(meta: dict, label: str) -> str | None:
    """'S2', 'Спикер 2', '2' или уже присвоенное имя -> 'S2'."""
    label = label.strip()
    known = set((meta.get("speaker_stats") or {}).keys()) | set((meta.get("speaker_names") or {}).keys())
    if label in known:
        return label
    m = re.fullmatch(r"(?:s|спикер|speaker)?\s*(\d+)", label, re.IGNORECASE)
    if m:
        return f"S{int(m.group(1))}"
    for sid, name in (meta.get("speaker_names") or {}).items():
        if name.lower() == label.lower():
            return sid
    return None


def render_line(meta: dict, u: dict) -> str:
    return f"[{fmt_tc(u['start'])}] {speaker_name(meta, u['speaker'])}: {u['text']}"


def speakers_summary(meta: dict) -> str:
    stats = meta.get("speaker_stats") or {}
    if not stats:
        return "спикеры не определены"
    parts = []
    for sid, st in sorted(stats.items(), key=lambda kv: -kv[1]["seconds"]):
        parts.append(f"{speaker_name(meta, sid)} [{sid}] — {fmt_tc(st['seconds'])} речи, с {fmt_tc(st['first'])}")
    return "; ".join(parts)


def render_transcript_md(mid: str) -> Path:
    meta = load_meta(mid)
    utts = read_json(mid, "transcript.json", []) or []
    lines = [
        f"# {meta.get('title') or mid}",
        "",
        f"Запись: {meta.get('recorded_at', '')[:16].replace('T', ' ')}, длительность {fmt_tc(meta.get('duration') or 0)}",
        f"Спикеры: {speakers_summary(meta)}",
        "",
    ]
    lines += [render_line(meta, u) for u in utts]
    p = MEETINGS / mid / "transcript.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# ---------- поиск ----------

def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е")
    return re.sub(r"[^\w\s]", " ", text)


def query_stems(query: str) -> list[str]:
    """Грубый «стемминг» для русского: обрезаем окончания, чтобы «регистрация» находила «регистрации»."""
    stems = []
    for w in normalize(query).split():
        if len(w) > 5:
            w = w[: max(4, len(w) - 2)]
        stems.append(w)
    return stems
