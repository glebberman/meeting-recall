"""MCP-сервер meeting-recall (stdio)."""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP, Image

from . import api

INSTRUCTIONS = """\
Локальный архив записей встреч: расшифровка с тайм-кодами, спикеры, кадры демонстрации экрана.
Порядок работы: list_meetings → meeting_status → get_transcript (постранично через offset) или search_transcript.
Что было на экране: list_frames показывает моменты смены экрана, get_frame / get_frames открывают кадры.
Спикеры размечены автоматически (Спикер 1, 2…): после того как пользователь скажет, кто есть кто,
вызовите rename_speakers. Если спикеры склеены или раздроблены, вызовите reprocess(from_stage="diarize", num_speakers=N).
Тайм-коды: чч:мм:сс, мм:сс или секунды. Готовые резюме можно сохранить через save_note."""

mcp = FastMCP("meeting-recall", instructions=INSTRUCTIONS)


@mcp.tool()
def list_meetings() -> str:
    """Список встреч в архиве: id, название, дата, длительность, статус обработки."""
    return api.meetings_table()


@mcp.tool()
def add_meeting(path: str, title: str = "", num_speakers: int = 0, language: str = "ru", vocabulary: str = "") -> str:
    """Добавить запись (видео или аудио) с этого компьютера и запустить обработку в фоне.

    path: полный путь к файлу (можно с ~). title: название встречи.
    num_speakers: сколько людей говорило, если известно (0 — определить автоматически).
    language: язык речи (ru, en; пусто — автоопределение).
    vocabulary: термины и имена через запятую — подсказка для распознавания.
    Ход обработки доступен через meeting_status."""
    meta = api.add_meeting(path, title, num_speakers, language, vocabulary)
    if meta.get("already_exists"):
        return f"Эта запись уже в архиве: {meta['id']}.\n\n" + api.status_text(meta["id"])
    return f"Добавлено: {meta['id']}. Обработка запущена в фоне.\n\n" + api.status_text(meta["id"])


@mcp.tool()
def meeting_status(meeting_id: str) -> str:
    """Статус обработки и сводка встречи: этап, длительность, спикеры, число реплик и кадров, заметки."""
    return api.status_text(meeting_id)


@mcp.tool()
def get_transcript(meeting_id: str, start: str = "", end: str = "", speaker: str = "", offset: int = 0,
                   limit_chars: int = 40000) -> str:
    """Транскрипт строками «[чч:мм:сс] Спикер: текст».

    start/end — фрагмент по времени; speaker — только реплики одного спикера (имя или «Спикер 2»).
    Длинный транскрипт отдаётся частями: если в конце есть подсказка offset=N, запросите следующую часть."""
    return api.transcript(meeting_id, start or None, end or None, speaker, offset, limit_chars)


@mcp.tool()
def search_transcript(meeting_id: str, query: str, context: int = 1, limit: int = 30) -> str:
    """Поиск по транскрипту с учётом окончаний русских слов. Возвращает реплики с тайм-кодами и соседние реплики."""
    return api.search(meeting_id, query, context, limit)


@mcp.tool()
def list_frames(meeting_id: str, start: str = "", end: str = "") -> str:
    """Моменты, когда менялась картинка на экране (демонстрация, слайды), с тем, что говорили в этот момент."""
    return api.frames_list(meeting_id, start or None, end or None)


@mcp.tool()
def get_frame(meeting_id: str, at: str, crop: str = ""):
    """Кадр видео на момент `at` (чч:мм:сс) — например, чтобы прочитать, что было на демонстрации экрана.

    crop — увеличить часть кадра в исходном разрешении: доли «x,y,ширина,высота» от 0 до 1
    (например «0.18,0.15,0.6,0.75» — окно звонка с демонстрацией). Сначала смотрите кадр целиком,
    затем увеличивайте нужную область, если мелкий текст не читается."""
    data, t, kind = api.frame_bytes(meeting_id, at, max_width=1600 if not crop else 1920, crop=crop)
    return [f"{kind}, {api.fmt_tc(t)}", Image(data=data, format="jpeg")]


@mcp.tool()
def get_frames(meeting_id: str, timestamps: list[str]):
    """Несколько кадров сразу (до 6), например все смены экрана в нужном фрагменте."""
    out = []
    for at in timestamps[:6]:
        data, t, kind = api.frame_bytes(meeting_id, at, max_width=1280)
        out += [f"[{api.fmt_tc(t)}] {kind}", Image(data=data, format="jpeg")]
    if len(timestamps) > 6:
        out.append(f"Показаны первые 6 из {len(timestamps)}; остальные запросите отдельно.")
    return out


@mcp.tool()
def rename_speakers(meeting_id: str, names: dict[str, str]) -> str:
    """Дать спикерам имена: {"Спикер 1": "Анна", "Спикер 2": "Директор"} (ключ — «Спикер N», «SN» или текущее имя)."""
    return api.rename_speakers(meeting_id, names)


@mcp.tool()
def reprocess(meeting_id: str, from_stage: str = "diarize", num_speakers: int = -1, vocabulary: str = "",
              language: str = "") -> str:
    """Переобработать встречу с этапа: audio, transcribe, diarize (по умолчанию), merge, frames.

    num_speakers: точное число говоривших (лучший способ исправить склеенных или раздробленных спикеров; -1 — не менять,
    0 — автоматически). Повторная разметка с другим числом спикеров берётся из кеша и занимает секунды.
    vocabulary/language: новые подсказка и язык для распознавания (нужно from_stage="transcribe"). Пусто — не менять."""
    return api.reprocess(
        meeting_id, from_stage,
        num_speakers=None if num_speakers < 0 else num_speakers,
        vocabulary=vocabulary or None,
        language=language or None,
    )


@mcp.tool()
def save_note(meeting_id: str, name: str, content: str) -> str:
    """Сохранить к встрече заметку в Markdown (резюме, список вопросов, итоги), чтобы вернуться к ней позже."""
    return "Сохранено: " + api.save_note(meeting_id, name, content)


@mcp.tool()
def get_note(meeting_id: str, name: str) -> str:
    """Прочитать сохранённую заметку встречи по имени."""
    return api.get_note(meeting_id, name)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
