"""Build the shareable source archive using an explicit list of public files."""
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
FILES = (
    "LICENSE", "README.md", "mr.py", "server.py", "requirements.txt", "setup.sh", "setup.cmd",
    "setup_models.py", "smoke_mcp.py", "make_release.py",
    "meeting_recall/__init__.py", "meeting_recall/api.py", "meeting_recall/pipeline.py",
    "meeting_recall/server.py", "meeting_recall/store.py",
)


if __name__ == "__main__":
    target = ROOT / "meeting-recall.zip"
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        archive = Path(tmp) / target.name
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as out:
            for name in FILES:
                out.write(ROOT / name, f"meeting-recall/{name}")
        os.replace(archive, target)
    print(target)
