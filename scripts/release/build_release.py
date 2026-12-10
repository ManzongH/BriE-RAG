from __future__ import annotations

import argparse
import json
import os
import re
import zipfile
from pathlib import Path


EXCLUDED_DIRECTORIES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "artifacts",
    "build",
    "dist",
    "venv",
}
EXCLUDED_FILE_NAMES = {".DS_Store"}
EXCLUDED_SUFFIXES = {
    ".ckpt",
    ".log",
    ".npy",
    ".npz",
    ".pickle",
    ".pkl",
    ".pt",
    ".pth",
    ".pyc",
    ".sqlite",
    ".sqlite3",
}
PRIVATE_LITERALS = (
    "/mnt" + "/h/",
    "root@" + "DESKTOP-",
    "BERDG" + "_RAG_",
)
SECRET_ASSIGNMENT = re.compile(
    r"(?i)(api[_-]?" + r"key|secret|password)\s*[:=]\s*['\"][^'\"]{8,}['\"]"
)


def iter_release_files(source: Path) -> list[Path]:
    source = source.resolve()
    files: list[Path] = []
    for current_root, directory_names, file_names in os.walk(source, topdown=True):
        directory_names[:] = sorted(
            name for name in directory_names if name not in EXCLUDED_DIRECTORIES
        )
        current = Path(current_root)
        for name in sorted(file_names):
            path = current / name
            if name in EXCLUDED_FILE_NAMES or path.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            files.append(path)
    return sorted(files, key=lambda path: path.relative_to(source).as_posix())


def validate_release_file(path: Path, source: Path) -> None:
    payload = path.read_bytes()
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError:
        return
    relative = path.relative_to(source).as_posix()
    for literal in PRIVATE_LITERALS:
        if literal in text:
            raise ValueError(f"private material in {relative}")
    if SECRET_ASSIGNMENT.search(text):
        raise ValueError(f"secret-like assignment in {relative}")


def build_release(source: Path, output: Path, archive_root: str = "BriE-RAG") -> dict:
    source = source.resolve()
    output = output.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"release source does not exist: {source}")
    if not archive_root or "/" in archive_root or "\\" in archive_root:
        raise ValueError("archive_root must be one directory name")

    files = [path for path in iter_release_files(source) if path.resolve() != output]
    for path in files:
        validate_release_file(path, source)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        with zipfile.ZipFile(temporary, "w") as archive:
            for path in files:
                relative = path.relative_to(source).as_posix()
                info = zipfile.ZipInfo(
                    filename=f"{archive_root}/{relative}",
                    date_time=(1980, 1, 1, 0, 0, 0),
                )
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(
                    info,
                    path.read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )
        temporary.replace(output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "source": str(source),
        "output": str(output),
        "archive_root": archive_root,
        "files": len(files),
        "bytes": output.stat().st_size,
    }


def build_parser() -> argparse.ArgumentParser:
    repository_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Build a deterministic, Git-free BriE-RAG reviewer archive"
    )
    parser.add_argument("--source", type=Path, default=repository_root)
    parser.add_argument(
        "--output",
        type=Path,
        default=repository_root.parent / "BriE-RAG.zip",
    )
    parser.add_argument("--archive-root", default="BriE-RAG")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = build_release(args.source, args.output, args.archive_root)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
