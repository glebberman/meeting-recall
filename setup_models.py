"""Download the local models used by this installation."""
import shutil
import tarfile
import tempfile
from pathlib import Path


import httpx
from huggingface_hub import snapshot_download
from filelock import FileLock

from meeting_recall import store

RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEG = "sherpa-onnx-pyannote-segmentation-3-0"
EMB = "wespeaker_en_voxceleb_resnet34_LM.onnx"


def download(url: str, dest: Path):
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
        response.raise_for_status()
        with dest.open("wb") as out:
            for chunk in response.iter_bytes():
                out.write(chunk)


def prepare_models():
    for tool in ("ffmpeg", "ffprobe"):
        store.tool_path(tool)
    store.MODELS.mkdir(parents=True, exist_ok=True)
    with FileLock(store.MODELS / ".setup.lock"), tempfile.TemporaryDirectory(dir=store.MODELS) as tmp:
        work = Path(tmp)
        seg = store.MODELS / SEG / "model.onnx"
        if not seg.is_file():
            archive = work / "seg.tar.bz2"
            download(f"{RELEASES}/speaker-segmentation-models/{SEG}.tar.bz2", archive)
            with tarfile.open(archive) as tar:
                member = next(m for m in tar if m.name.removeprefix("./") == f"{SEG}/model.onnx" and m.isfile())
                with tar.extractfile(member) as src, (work / "model.onnx").open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            seg.parent.mkdir(exist_ok=True)
            (work / "model.onnx").replace(seg)
        if not (store.MODELS / EMB).is_file():
            download(f"{RELEASES}/speaker-recongition-models/{EMB}", work / EMB)
            (work / EMB).replace(store.MODELS / EMB)
    if not Path(store.WHISPER_MODEL).is_dir():
        snapshot_download(store.WHISPER_MODEL)
    print("Модели готовы.")


if __name__ == "__main__":
    prepare_models()
