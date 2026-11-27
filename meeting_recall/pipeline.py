"""Обработка записи: аудио -> Whisper -> спикеры -> склейка -> кадры экрана."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import traceback
import wave
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from filelock import FileLock, Timeout

from . import store
from .store import MEETINGS, MODELS, fmt_tc, load_meta, read_json, tool_path, update_meta, write_json

SAMPLE_RATE = 16000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@contextmanager
def processing_lock(mid: str):
    """Одна обработка за раз: Whisper и диаризация занимают GPU и память."""
    MEETINGS.mkdir(parents=True, exist_ok=True)
    lock = FileLock(MEETINGS / ".lock")
    try:
        lock.acquire(timeout=0)
    except Timeout:
        update_meta(mid, status="queued", stage="ждёт окончания другой обработки")
        log("жду завершения другой обработки")
        lock.acquire()
    try:
        yield
    finally:
        lock.release()



# ---------- этапы ----------

def probe(src: Path) -> dict:
    out = subprocess.run(
        [tool_path("ffprobe"), "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
         "-of", "json", str(src)],
        capture_output=True, encoding="utf-8", errors="replace", check=True,
    ).stdout
    info = json.loads(out)
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    return {
        "duration": float(info.get("format", {}).get("duration") or 0),
        "has_video": video is not None and src.suffix.lower() not in {".mp3", ".m4a", ".wav", ".ogg", ".opus"},
        "video_size": f"{video.get('width')}x{video.get('height')}" if video else None,
        "audio_streams": sum(1 for s in streams if s.get("codec_type") == "audio"),
    }


def stage_audio(mid: str, meta: dict) -> None:
    src = Path(meta["source"])
    if not src.exists():
        raise FileNotFoundError(f"Исходный файл не найден: {src}")
    info = probe(src)
    update_meta(mid, **info)
    out = MEETINGS / mid / "audio.wav"
    # Если дорожек несколько (OBS: общий звук + микрофон), смешиваем все.
    n = info["audio_streams"]
    cmd = [tool_path("ffmpeg"), "-hide_banner", "-nostats", "-y", "-i", str(src)]
    if n > 1:
        cmd += ["-filter_complex", "".join(f"[0:a:{i}]" for i in range(n)) + f"amix=inputs={n}:normalize=0[a]", "-map", "[a]"]
    else:
        cmd += ["-vn"]
    cmd += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    (MEETINGS / mid / "diarization_raw.json").unlink(missing_ok=True)  # кеш разметки устарел
    log(f"аудио: {fmt_tc(info['duration'])}, дорожек {n}")


def load_audio(mid: str) -> np.ndarray:
    with wave.open(str(MEETINGS / mid / "audio.wav"), "rb") as w:
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def stage_transcribe(mid: str, meta: dict) -> None:
    audio = load_audio(mid)
    if os.environ.get("MR_FAKE_ASR"):
        result = _fake_asr(len(audio) / SAMPLE_RATE)
    elif store.USE_MLX:
        import mlx_whisper

        kwargs = dict(
            path_or_hf_repo=store.WHISPER_MODEL,
            language=meta.get("language") or None,
            word_timestamps=True,
            condition_on_previous_text=False,
            verbose=False,
        )
        if meta.get("vocabulary"):
            kwargs["initial_prompt"] = meta["vocabulary"]
        try:
            result = mlx_whisper.transcribe(audio, hallucination_silence_threshold=2.0, **kwargs)
        except TypeError:
            result = mlx_whisper.transcribe(audio, **kwargs)
    else:
        from faster_whisper import WhisperModel

        model = WhisperModel(store.WHISPER_MODEL, device="cpu", compute_type="int8")
        stream, info = model.transcribe(
            audio, language=meta.get("language") or None, initial_prompt=meta.get("vocabulary") or None,
            word_timestamps=True, condition_on_previous_text=False, hallucination_silence_threshold=2.0,
        )
        result = {"language": info.language, "segments": (
            {"start": seg.start, "end": seg.end, "text": seg.text,
             "words": [dict(start=w.start, end=w.end, word=w.word, probability=w.probability)
                       for w in seg.words or []]}
            for seg in stream
        )}
    segments = []
    for s in result.get("segments", []):
        words = [
            {"start": float(w["start"]), "end": float(w["end"]), "word": w["word"], "p": round(float(w.get("probability", 0)), 3)}
            for w in s.get("words", []) or []
        ]
        segments.append({"start": float(s["start"]), "end": float(s["end"]), "text": s["text"].strip(), "words": words})
    write_json(mid, "whisper.json", {"language": result.get("language"), "segments": segments})
    log(f"распознано сегментов: {len(segments)}")


def stage_diarize(mid: str, meta: dict) -> None:
    """Автоматическая разметка (на длинной записи она дробит людей на мелкие кластеры), затем
    крупные кластеры остаются спикерами, а мелкие присоединяются к ближайшему по голосу.
    Сырая разметка и «голосовые отпечатки» кластеров кешируются: смена num_speakers занимает секунды."""
    num = int(meta.get("num_speakers") or 0)
    thr = float(meta.get("cluster_threshold") or 0.5)
    emb_name = meta.get("embedding_model") or store.EMBEDDING_MODEL
    raw = read_json(mid, "diarization_raw.json")
    if not raw or raw.get("model") != emb_name or raw.get("threshold") != thr:
        audio = load_audio(mid)
        if os.environ.get("MR_FAKE_DIAR"):
            raw = _fake_raw(len(audio) / SAMPLE_RATE)
        else:
            raw = _sherpa_raw(mid, audio, emb_name, thr)
        raw.update(model=emb_name, threshold=thr)
        write_json(mid, "diarization_raw.json", raw)
        log(f"сырая разметка: сегментов {len(raw['segments'])}, кластеров {len(raw['clusters'])}")
    else:
        log("сырая разметка из кеша")
    segs, mapping = relabel_clusters(raw, num)
    write_json(mid, "diarization.json", segs)
    log(f"спикеров: {len(set(mapping.values()))} (num_speakers={num or 'авто'}), объединено кластеров: "
        f"{sum(1 for k, v in mapping.items() if k != v)}")


def _sherpa_raw(mid: str, audio: np.ndarray, emb_name: str, thr: float) -> dict:
    import sherpa_onnx

    seg_model = MODELS / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
    emb_model = MODELS / emb_name
    if not emb_model.exists():
        raise FileNotFoundError(f"Нет модели голосовых отпечатков {emb_model}: повторите установку по README")
    threads = max(2, (os.cpu_count() or 4) - 2)
    try:
        segmentation = sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_model)),
            num_threads=threads,
        )
        embedding = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb_model), num_threads=threads)
    except TypeError:
        segmentation = sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_model)),
        )
        embedding = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb_model))
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=segmentation,
        embedding=embedding,
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=thr),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("Неверная конфигурация диаризации: проверьте модели в папке models/")
    last = [0.0]

    def progress(done: int, total: int) -> int:
        if time.time() - last[0] > 15:
            last[0] = time.time()
            update_meta(mid, stage=f"спикеры: {100 * done // max(total, 1)}%")
        return 0

    result = sherpa_onnx.OfflineSpeakerDiarization(config).process(audio, callback=progress).sort_by_start_time()
    segs = [{"start": float(r.start), "end": float(r.end), "speaker": int(r.speaker)} for r in result]

    update_meta(mid, stage="спикеры: отпечатки голосов")
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(embedding)
    clusters = {}
    for spk in sorted({s["speaker"] for s in segs}):
        mine = sorted((s for s in segs if s["speaker"] == spk), key=lambda s: s["start"] - s["end"])
        vecs = []
        for s in [s for s in mine if s["end"] - s["start"] >= 1.0][:20] or mine[:1]:
            chunk = audio[int(s["start"] * SAMPLE_RATE): int(min(s["end"], s["start"] + 15) * SAMPLE_RATE)]
            if len(chunk) < SAMPLE_RATE // 4:
                continue
            stream = extractor.create_stream()
            stream.accept_waveform(sample_rate=SAMPLE_RATE, waveform=chunk)
            stream.input_finished()
            if extractor.is_ready(stream):
                v = np.asarray(extractor.compute(stream), dtype=np.float32)
                vecs.append(v / (np.linalg.norm(v) + 1e-9))
        centroid = None
        if vecs:
            c = np.mean(vecs, axis=0)
            centroid = [round(float(x), 5) for x in c / (np.linalg.norm(c) + 1e-9)]
        clusters[str(spk)] = {"dur": round(sum(s["end"] - s["start"] for s in mine), 2), "centroid": centroid}
    return {"segments": segs, "clusters": clusters}


def relabel_clusters(raw: dict, num: int) -> tuple[list[dict], dict[int, int]]:
    """Оставляет крупнейшие кластеры (num штук или по доле речи) и присоединяет остальные к ближайшему по голосу."""
    cl = {int(k): v for k, v in raw["clusters"].items()}
    order = sorted(cl, key=lambda k: -cl[k]["dur"])
    total = sum(v["dur"] for v in cl.values()) or 1.0
    if num > 0:
        keep = order[:num]
    else:
        keep = [k for k in order if cl[k]["dur"] >= max(20.0, 0.02 * total)] or order[:1]
    mapping = {k: k for k in keep}
    for k in order:
        if k in mapping:
            continue
        ck = cl[k].get("centroid")
        best, best_sim = keep[0], -2.0
        if ck is not None:
            for kk in keep:
                cc = cl[kk].get("centroid")
                if cc is None:
                    continue
                sim = float(np.dot(ck, cc))
                if sim > best_sim:
                    best, best_sim = kk, sim
        mapping[k] = best
    segs = [dict(s, speaker=mapping[s["speaker"]]) for s in raw["segments"]]
    return segs, mapping


# Фразы, которые Whisper «слышит» в тишине: обучен на субтитрах. Реплика из одних таких фраз выбрасывается.
HALLUCINATIONS = re.compile(
    r"^(?:\s*(?:продолжение следует|субтитры (?:сделал|создавал|делал)\s*\S*|редактор субтитров[^.]*|"
    r"корректор [а-я]\.\s*[а-я]+|спасибо за просмотр|подписывайтесь на (?:наш )?канал)[\s.!…,]*)+$",
    re.IGNORECASE,
)


def stage_merge(mid: str, meta: dict) -> None:
    whisper = read_json(mid, "whisper.json", {}) or {}
    diar = read_json(mid, "diarization.json", []) or []
    utts = [u for u in merge(whisper.get("segments", []), diar) if not HALLUCINATIONS.match(u["text"])]
    write_json(mid, "transcript.json", utts)
    stats: dict[str, dict] = {}
    for u in utts:
        st = stats.setdefault(u["speaker"], {"seconds": 0.0, "first": u["start"], "utterances": 0})
        st["seconds"] += u["end"] - u["start"]
        st["utterances"] += 1
    update_meta(mid, speaker_stats=stats, utterances=len(utts))
    store.render_transcript_md(mid)
    log(f"реплик: {len(utts)}")


def stage_frames(mid: str, meta: dict) -> None:
    meta = load_meta(mid)
    if not meta.get("has_video"):
        log("видео нет — кадры пропущены")
        update_meta(mid, frames=0)
        return
    fdir = MEETINGS / mid / "frames"
    if fdir.exists():
        for p in fdir.glob("*.jpg"):
            p.unlink()
    fdir.mkdir(exist_ok=True)
    thr = float(meta.get("scene_threshold") or 0.08)
    max_gap = int(meta.get("frame_max_gap") or 60)
    select = f"select='eq(n,0)+gt(scene,{thr})+gte(t-prev_selected_t,{max_gap})',scale='min(1280,iw)':-2,showinfo"
    base = [tool_path("ffmpeg"), "-hide_banner", "-nostats", "-y"]
    kf = _keyframe_interval(meta["source"])
    if kf is not None and kf <= 4.0:
        # Ключевые кадры частые: декодируем только их — в десятки раз быстрее полного декодирования.
        base += ["-skip_frame", "nokey", "-i", meta["source"], "-an", "-sn", "-vf", select]
        log(f"кадры: только ключевые (интервал {kf:.1f} с)")
    else:
        if sys.platform == "darwin":
            base += ["-hwaccel", "videotoolbox"]
        base += ["-i", meta["source"], "-an", "-sn", "-vf", "fps=1," + select]
    tail = ["-q:v", "4", str(fdir / "f_%05d.jpg")]
    proc = subprocess.run(base + ["-fps_mode", "vfr"] + tail, capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        proc = subprocess.run(base + ["-vsync", "vfr"] + tail, capture_output=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg (кадры): " + proc.stderr[-1500:])
    times = [float(m.group(2)) for m in re.finditer(r"\bn:\s*(\d+)\b.*?\bpts_time:\s*([\d.]+)", proc.stderr)]
    files = sorted(fdir.glob("f_*.jpg"))
    frames = [{"t": t, "file": f.name} for t, f in zip(times, files)]
    frames = _collapse_bursts(frames, fdir, min_gap=float(meta.get("frame_min_gap") or 4))
    write_json(mid, "frames.json", frames)
    update_meta(mid, frames=len(frames))
    log(f"кадров экрана: {len(frames)}")


def _keyframe_interval(src: str) -> float | None:
    """Медианный интервал между ключевыми кадрами в первых двух минутах видео."""
    try:
        out = subprocess.run(
            [tool_path("ffprobe"), "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
             "-show_entries", "frame=pts_time", "-of", "csv=p=0", "-read_intervals", "%+120", src],
            capture_output=True, encoding="utf-8", errors="replace", timeout=60,
        ).stdout
        ts = sorted(float(x.strip().strip(",")) for x in out.split() if x.strip().strip(",") not in ("", "N/A"))
    except (subprocess.SubprocessError, ValueError):
        return None
    gaps = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    return sorted(gaps)[len(gaps) // 2] if len(gaps) >= 3 else None


def _collapse_bursts(frames: list[dict], fdir: Path, min_gap: float) -> list[dict]:
    """Прокрутка и анимации дают серии кадров подряд — оставляем последний кадр серии (итоговое состояние)."""
    kept: list[dict] = []
    for fr in frames:
        if kept and fr["t"] - kept[-1]["t"] < min_gap and kept[-1]["t"] > 0:
            (fdir / kept[-1]["file"]).unlink(missing_ok=True)
            kept[-1] = fr
        else:
            kept.append(fr)
    for fr in kept:
        new = f"t{int(fr['t']):06d}.jpg"
        (fdir / fr["file"]).rename(fdir / new)
        fr["file"] = new
    return kept


STAGE_FUNCS = {
    "audio": stage_audio,
    "transcribe": stage_transcribe,
    "diarize": stage_diarize,
    "merge": stage_merge,
    "frames": stage_frames,
}

STAGE_LABELS = {
    "audio": "извлечение аудио",
    "transcribe": "распознавание речи",
    "diarize": "определение спикеров",
    "merge": "сборка транскрипта",
    "frames": "кадры экрана",
}


# Что пересчитывать при перезапуске с этапа: кадры не зависят от речи, спикеры — от распознавания.
RERUN = {
    "audio": store.STAGES,
    "transcribe": ["transcribe", "merge"],
    "diarize": ["diarize", "merge"],
    "merge": ["merge"],
    "frames": ["frames"],
}


def run(mid: str, from_stage: str | None = None) -> None:
    stages = RERUN[from_stage] if from_stage else store.STAGES
    with processing_lock(mid):
        t0 = time.time()
        update_meta(mid, status="processing", error=None, started_at=t0)
        timings = load_meta(mid).get("timings") or {}
        try:
            for st in stages:
                update_meta(mid, stage=STAGE_LABELS[st])
                log(f"этап: {STAGE_LABELS[st]}")
                ts = time.time()
                STAGE_FUNCS[st](mid, load_meta(mid))
                timings[st] = round(time.time() - ts, 1)
                update_meta(mid, timings=timings)
        except Exception as exc:  # noqa: BLE001
            log(traceback.format_exc())
            update_meta(mid, status="error", error=f"{type(exc).__name__}: {exc}")
            raise
        update_meta(mid, status="done", stage="готово", finished_at=time.time())
        log(f"готово за {fmt_tc(time.time() - t0)}")


# ---------- склейка слов и спикеров ----------

def merge(segments: list[dict], diar: list[dict], max_gap: float = 2.0, max_len: float = 45.0) -> list[dict]:
    """Каждому слову — спикер с наибольшим перекрытием; подряд идущие слова одного спикера — в реплику."""
    words = []
    for si, s in enumerate(segments):
        ws = s.get("words") or [{"start": s["start"], "end": s["end"], "word": " " + s["text"]}]
        words.extend(dict(w, seg=si) for w in ws if w["word"].strip())
    if not words:
        return []

    order: dict[int, str] = {}

    def label(spk: int) -> str:
        if spk not in order:
            order[spk] = f"S{len(order) + 1}"
        return order[spk]

    j = 0
    prev = None
    for w in words:
        mid_t = (w["start"] + w["end"]) / 2
        while j < len(diar) and diar[j]["end"] < w["start"] - 1.0:
            j += 1
        best, best_ov = None, 0.0
        k = j
        while k < len(diar) and diar[k]["start"] <= w["end"] + 1.0:
            d = diar[k]
            ov = min(d["end"], w["end"]) - max(d["start"], w["start"])
            if ov > best_ov:
                best, best_ov = d["speaker"], ov
            elif best is None and d["start"] - 1.0 <= mid_t <= d["end"] + 1.0:
                best = d["speaker"]
            k += 1
        w["spk"] = best if best is not None else prev
        prev = w["spk"]

    _smooth_runs(words)

    utts: list[dict] = []
    for w in words:
        spk = label(w["spk"]) if w["spk"] is not None else "S?"
        cur = utts[-1] if utts else None
        new = (
            cur is None
            or cur["speaker"] != spk
            or w["start"] - cur["end"] > max_gap
            or (cur["end"] - cur["start"] > max_len and cur["text"].rstrip().endswith((".", "?", "!")))
        )
        if new:
            utts.append({"start": round(w["start"], 2), "end": round(w["end"], 2), "speaker": spk, "text": w["word"].strip()})
        else:
            cur["text"] += w["word"] if w["word"].startswith(" ") else " " + w["word"]
            cur["end"] = round(w["end"], 2)
    for u in utts:
        u["text"] = re.sub(r"\s+", " ", u["text"]).strip()
    return utts


def _smooth_runs(words: list[dict], max_words: int = 2, max_dur: float = 1.5, majority: float = 0.6) -> None:
    """Границы спикеров и слов Whisper расходятся на доли секунды, и одно-два слова на стыке уходят соседу.
    Внутри одной фразы Whisper такие короткие обрывки отдаём говорящему, которому принадлежит фраза."""
    by_seg: dict[int, list[dict]] = {}
    for w in words:
        by_seg.setdefault(w["seg"], []).append(w)
    for ws in by_seg.values():
        runs: list[list[dict]] = []
        for w in ws:
            if runs and runs[-1][0]["spk"] == w["spk"]:
                runs[-1].append(w)
            else:
                runs.append([w])
        if len(runs) < 2:
            continue
        counts: dict = {}
        for w in ws:
            counts[w["spk"]] = counts.get(w["spk"], 0) + 1
        main_spk, main_n = max(counts.items(), key=lambda kv: kv[1])
        for i, run in enumerate(runs):
            short = len(run) <= max_words and run[-1]["end"] - run[0]["start"] <= max_dur
            if not short:
                continue
            left = runs[i - 1][0]["spk"] if i > 0 else None
            right = runs[i + 1][0]["spk"] if i + 1 < len(runs) else None
            if left is not None and left == right:
                target = left  # обрывок между двумя кусками одного спикера
            elif (i == 0 or i == len(runs) - 1) and main_n / len(ws) >= majority:
                target = main_spk  # обрывок на краю фразы
            else:
                continue
            for w in run:
                w["spk"] = target


# ---------- заглушки для тестов без моделей ----------

def _fake_asr(duration: float) -> dict:
    segs, t, i = [], 0.5, 0
    while t + 3 < duration:
        words = [{"start": t + k * 0.5, "end": t + k * 0.5 + 0.4, "word": f" слово{i}_{k}", "probability": 0.9} for k in range(5)]
        words[-1]["word"] += "."
        segs.append({"start": t, "end": t + 2.5, "text": "".join(w["word"] for w in words), "words": words})
        t += 3.5
        i += 1
    return {"language": "ru", "segments": segs}


def _fake_raw(duration: float) -> dict:
    """Три «настоящих» спикера и один мелкий кластер-обрывок, похожий на спикера 1."""
    segs, t, i = [], 0.0, 0
    while t < duration:
        spk = 3 if i % 7 == 6 else i % 3
        length = 1.0 if spk == 3 else 7.0
        segs.append({"start": t, "end": min(duration, t + length), "speaker": spk})
        t += length
        i += 1
    basis = np.eye(4, dtype=np.float32)
    cents = {0: basis[0], 1: basis[1], 2: basis[2], 3: (0.9 * basis[1] + 0.1 * basis[3])}
    clusters = {}
    for k, c in cents.items():
        c = c / np.linalg.norm(c)
        clusters[str(k)] = {"dur": sum(s["end"] - s["start"] for s in segs if s["speaker"] == k), "centroid": [float(x) for x in c]}
    return {"segments": segs, "clusters": clusters}
