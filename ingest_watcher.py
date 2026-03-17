#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".mxf", ".ts"}
TEMP_EXTENSIONS = {".part", ".tmp", ".upload", ".partial"}


@dataclass
class FileState:
    size: int
    mtime: float
    stable_count: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch an ingest directory and auto-run pipeline.py")
    parser.add_argument("--watch-dir", required=True, help="Incoming media directory")
    parser.add_argument("--work-dir", required=True, help="Working directory for claimed files")
    parser.add_argument("--done-dir", required=True, help="Finished source files directory")
    parser.add_argument("--failed-dir", required=True, help="Failed source files directory")
    parser.add_argument("--output-root", required=True, help="Root directory for pipeline outputs")
    parser.add_argument("--poll-interval", type=int, default=10, help="Directory scan interval in seconds")
    parser.add_argument("--stable-cycles", type=int, default=3, help="How many unchanged scans before processing")
    parser.add_argument("--min-age", type=int, default=60, help="Minimum file age in seconds before processing")
    parser.add_argument(
        "--manifest-path",
        help="Optional JSONL event log path, default is <output-root>/ingest-history.jsonl",
    )
    parser.add_argument("--python-bin", default=sys.executable, help="Python executable used to run pipeline.py")
    parser.add_argument(
        "--pipeline-script",
        default=str(Path(__file__).resolve().parent / "pipeline.py"),
        help="Path to pipeline.py",
    )
    parser.add_argument("--programs-csv", help="Programs CSV passed through to pipeline")
    parser.add_argument("--performers-csv", help="Performers CSV passed through to pipeline")
    parser.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
        help="Ollama API base URL",
    )
    parser.add_argument(
        "--ollama-model",
        default=os.environ.get("OLLAMA_MODEL", "qwen2.5:14b"),
        help="Ollama model",
    )
    parser.add_argument("--skip-llm", action="store_true", help="Skip Ollama labeling")
    parser.add_argument("--transcribe-model", default="large-v3", help="ASR model")
    parser.add_argument("--transcribe-language", default="zh", help="ASR language")
    parser.add_argument("--transcribe-engine", default="auto", help="ASR engine passed to pipeline")
    parser.add_argument("--transcribe-command", help="External ASR command template passed to pipeline")
    parser.add_argument("--min-silence", type=float, default=1.5, help="Minimum silence duration")
    parser.add_argument("--silence-noise", default="-32dB", help="Silence threshold")
    parser.add_argument("--min-segment", type=float, default=20.0, help="Minimum segment duration")
    parser.add_argument("--max-segment", type=float, default=900.0, help="Maximum segment duration")
    parser.add_argument("--clip-mode", default="crop", help="Clip export mode passed to pipeline")
    parser.add_argument("--clip-width", type=int, default=1080, help="Export clip width")
    parser.add_argument("--clip-height", type=int, default=1920, help="Export clip height")
    parser.add_argument("--llm-timeout", type=int, default=120, help="LLM timeout seconds")
    return parser.parse_args()


def ensure_dirs(paths: list[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def should_ignore(path: Path) -> bool:
    if not path.is_file():
        return True
    if path.name.startswith("."):
        return True
    if path.suffix.lower() in TEMP_EXTENSIONS:
        return True
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        return True
    return False


def append_manifest(manifest_path: Path, event: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def claim_file(src: Path, work_dir: Path) -> Path:
    target = work_dir / src.name
    if target.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        target = work_dir / f"{src.stem}_{timestamp}{src.suffix}"
    return src.rename(target)


def build_output_dir(output_root: Path, media_path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_root / f"{media_path.stem}_{stamp}"


def build_pipeline_command(args: argparse.Namespace, video_path: Path, out_dir: Path) -> list[str]:
    cmd = [
        args.python_bin,
        args.pipeline_script,
        "--video",
        str(video_path),
        "--out-dir",
        str(out_dir),
        "--transcribe-engine",
        args.transcribe_engine,
        "--transcribe-model",
        args.transcribe_model,
        "--transcribe-language",
        args.transcribe_language,
        "--ollama-url",
        args.ollama_url,
        "--ollama-model",
        args.ollama_model,
        "--llm-timeout",
        str(args.llm_timeout),
        "--min-silence",
        str(args.min_silence),
        "--silence-noise",
        args.silence_noise,
        "--min-segment",
        str(args.min_segment),
        "--max-segment",
        str(args.max_segment),
        "--clip-mode",
        args.clip_mode,
        "--clip-width",
        str(args.clip_width),
        "--clip-height",
        str(args.clip_height),
    ]
    if args.programs_csv:
        cmd.extend(["--programs-csv", args.programs_csv])
    if args.performers_csv:
        cmd.extend(["--performers-csv", args.performers_csv])
    if args.transcribe_command:
        cmd.extend(["--transcribe-command", args.transcribe_command])
    if args.skip_llm:
        cmd.append("--skip-llm")
    return cmd


def process_file(args: argparse.Namespace, manifest_path: Path, work_path: Path, output_root: Path, done_dir: Path, failed_dir: Path) -> None:
    out_dir = build_output_dir(output_root, work_path)
    cmd = build_pipeline_command(args, work_path, out_dir)
    started = datetime.now().isoformat(timespec="seconds")
    append_manifest(
        manifest_path,
        {
            "event": "start",
            "time": started,
            "file": str(work_path),
            "output_dir": str(out_dir),
            "command": cmd,
        },
    )
    result = subprocess.run(cmd, text=True, capture_output=True)
    log_path = out_dir / "pipeline.log"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "\n".join(
            [
                f"returncode={result.returncode}",
                "",
                "[stdout]",
                result.stdout,
                "",
                "[stderr]",
                result.stderr,
            ]
        ),
        encoding="utf-8",
    )
    target_dir = done_dir if result.returncode == 0 else failed_dir
    final_media = target_dir / work_path.name
    shutil.move(str(work_path), str(final_media))
    append_manifest(
        manifest_path,
        {
            "event": "finish" if result.returncode == 0 else "fail",
            "time": datetime.now().isoformat(timespec="seconds"),
            "file": str(final_media),
            "output_dir": str(out_dir),
            "log": str(log_path),
            "returncode": result.returncode,
        },
    )


def main() -> int:
    args = parse_args()
    watch_dir = Path(args.watch_dir).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    done_dir = Path(args.done_dir).expanduser().resolve()
    failed_dir = Path(args.failed_dir).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    manifest_path = (
        Path(args.manifest_path).expanduser().resolve()
        if args.manifest_path
        else (output_root / "ingest-history.jsonl")
    )
    ensure_dirs([watch_dir, work_dir, done_dir, failed_dir, output_root])

    states: dict[str, FileState] = {}
    print(f"watching: {watch_dir}")
    print(f"output_root: {output_root}")

    while True:
        seen: set[str] = set()
        now = time.time()
        for path in sorted(watch_dir.iterdir()):
            if should_ignore(path):
                continue
            key = str(path)
            seen.add(key)
            stat = path.stat()
            age = now - stat.st_mtime
            previous = states.get(key)
            if previous and previous.size == stat.st_size and previous.mtime == stat.st_mtime:
                previous.stable_count += 1
            else:
                previous = FileState(size=stat.st_size, mtime=stat.st_mtime, stable_count=1)
                states[key] = previous

            if age < args.min_age:
                continue
            if previous.stable_count < args.stable_cycles:
                continue

            claimed = claim_file(path, work_dir)
            states.pop(key, None)
            print(f"processing: {claimed}")
            process_file(args, manifest_path, claimed, output_root, done_dir, failed_dir)

        for key in list(states):
            if key not in seen:
                states.pop(key, None)

        time.sleep(args.poll_interval)


if __name__ == "__main__":
    raise SystemExit(main())
