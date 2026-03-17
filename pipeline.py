#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass
class TranscriptLine:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    index: int
    start: float
    end: float
    duration: float
    transcript: str
    guessed_title: str
    guessed_performers: str
    source: str
    notes: str


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def seconds_to_hhmmss(value: float) -> str:
    total = max(0, int(round(value)))
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def sanitize_filename(name: str) -> str:
    clean = re.sub(r"[^\w\-\u4e00-\u9fff]+", "_", name.strip())
    clean = clean.strip("_")
    return clean or "untitled"


def ffprobe_duration(video_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    result = run(cmd)
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def detect_silences(video_path: Path, noise: str, min_silence: float) -> list[tuple[str, float]]:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(video_path),
        "-af",
        f"silencedetect=noise={noise}:d={min_silence}",
        "-f",
        "null",
        "-",
    ]
    result = run(cmd, check=False)
    output = (result.stderr or "") + "\n" + (result.stdout or "")
    events: list[tuple[str, float]] = []
    for line in output.splitlines():
        if "silence_start:" in line:
            value = float(line.rsplit("silence_start:", 1)[1].strip())
            events.append(("start", value))
        elif "silence_end:" in line:
            value = float(line.rsplit("silence_end:", 1)[1].split("|", 1)[0].strip())
            events.append(("end", value))
    return events


def build_segments_from_silence(
    duration: float,
    silence_events: list[tuple[str, float]],
    min_segment: float,
    max_segment: float,
) -> list[tuple[float, float, str]]:
    cut_points = {0.0, duration}
    for event_type, ts in silence_events:
        if event_type == "start":
            cut_points.add(max(0.0, ts))
        elif event_type == "end":
            cut_points.add(min(duration, ts))
    ordered = sorted(cut_points)
    raw_segments: list[tuple[float, float, str]] = []
    for start, end in zip(ordered, ordered[1:]):
        seg_len = end - start
        if seg_len < min_segment:
            continue
        if seg_len <= max_segment:
            raw_segments.append((start, end, "silence"))
            continue
        chunk_start = start
        while chunk_start < end:
            chunk_end = min(chunk_start + max_segment, end)
            raw_segments.append((chunk_start, chunk_end, "max_segment_split"))
            chunk_start = chunk_end
    if not raw_segments:
        return [(0.0, duration, "fallback_full_video")]
    return raw_segments


def load_transcript(path: Path | None) -> list[TranscriptLine]:
    if path is None or not path.exists():
        return []
    data = json.loads(path.read_text())
    if isinstance(data, dict) and isinstance(data.get("segments"), list):
        data = data["segments"]
    items: list[TranscriptLine] = []
    for row in data:
        items.append(
            TranscriptLine(
                start=float(row["start"]),
                end=float(row["end"]),
                text=str(row.get("text", "")).strip(),
            )
        )
    return items


def collect_transcript(lines: list[TranscriptLine], start: float, end: float) -> str:
    text_parts = []
    for line in lines:
        overlap = min(end, line.end) - max(start, line.start)
        if overlap > 0:
            text_parts.append(line.text)
    merged = " ".join(part for part in text_parts if part)
    return re.sub(r"\s+", " ", merged).strip()


def load_csv_rows(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def serialize_transcript(lines: list[TranscriptLine]) -> list[dict[str, Any]]:
    return [{"start": line.start, "end": line.end, "text": line.text} for line in lines]


def detect_transcribe_engine() -> str | None:
    for engine in ("mlx_whisper", "whisper"):
        if shutil.which(engine):
            return engine
    return None


def load_generated_transcript(path: Path) -> list[TranscriptLine]:
    if not path.exists():
        raise FileNotFoundError(f"transcript output not found: {path}")
    return load_transcript(path)


def transcribe_with_whisper_cli(
    engine: str,
    video_path: Path,
    out_path: Path,
    model: str,
    language: str,
) -> list[TranscriptLine]:
    with tempfile.TemporaryDirectory(prefix="video_auto_splitter_asr_") as tmpdir:
        tmp_path = Path(tmpdir)
        cmd = [
            engine,
            str(video_path),
            "--model",
            model,
            "--language",
            language,
            "--output_format",
            "json",
            "--output_dir",
            str(tmp_path),
        ]
        if engine == "whisper":
            cmd.extend(["--task", "transcribe", "--verbose", "False"])
        result = run(cmd, check=False)
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout).strip() or f"{engine} failed")
        generated = tmp_path / f"{video_path.stem}.json"
        lines = load_generated_transcript(generated)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(serialize_transcript(lines), ensure_ascii=False, indent=2))
        return lines


def transcribe_with_external_command(
    command_template: str,
    video_path: Path,
    out_path: Path,
    model: str,
    language: str,
) -> list[TranscriptLine]:
    cmd = command_template.format(
        input=shlex.quote(str(video_path)),
        output=shlex.quote(str(out_path)),
        model=shlex.quote(model),
        language=shlex.quote(language),
    )
    result = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or result.stdout).strip() or "external transcribe command failed")
    return load_generated_transcript(out_path)


def prepare_transcript(args: argparse.Namespace, out_dir: Path, video_path: Path) -> tuple[list[TranscriptLine], str]:
    if args.transcript_json:
        transcript_path = Path(args.transcript_json).expanduser()
        return load_transcript(transcript_path), f"existing transcript: {transcript_path}"

    if args.transcribe_engine == "none":
        return [], "transcription disabled"

    out_path = out_dir / "transcript.json"
    engine = args.transcribe_engine
    if engine == "auto":
        engine = detect_transcribe_engine()
        if engine is None and args.transcribe_command:
            engine = "external"
        if engine is None:
            default_external = Path(__file__).resolve().parent / "tools" / "asr_faster_whisper.py"
            if default_external.exists():
                args.transcribe_command = (
                    f"python3 {shlex.quote(str(default_external))} "
                    "--input {input} --output {output} --model {model} --language {language}"
                )
                engine = "external"
    if engine is None:
        raise RuntimeError(
            "no ASR engine found; install `whisper` or `mlx_whisper`, or pass --transcribe-command"
        )

    if engine == "external":
        if not args.transcribe_command:
            raise RuntimeError("--transcribe-command is required when --transcribe-engine=external")
        lines = transcribe_with_external_command(
            args.transcribe_command,
            video_path,
            out_path,
            args.transcribe_model,
            args.transcribe_language,
        )
        return lines, f"generated transcript via external command: {out_path}"

    if engine not in {"whisper", "mlx_whisper"}:
        raise RuntimeError(f"unsupported transcribe engine: {engine}")

    lines = transcribe_with_whisper_cli(
        engine,
        video_path,
        out_path,
        args.transcribe_model,
        args.transcribe_language,
    )
    return lines, f"generated transcript via {engine}: {out_path}"


def build_prompt(
    segment: Segment,
    programs: list[dict[str, str]],
    performers: list[dict[str, str]],
) -> str:
    programs_text = json.dumps(programs[:50], ensure_ascii=False)
    performers_text = json.dumps(performers[:100], ensure_ascii=False)
    transcript = segment.transcript or "无逐字稿"
    return (
        "你是晚会节目拆条助手。"
        "根据节目单候选、演员候选和片段逐字稿，给当前片段生成节目标题与演出者。"
        "如果证据不足，明确写“待确认”，不要瞎编。"
        "输出严格 JSON，键为 title, performers, notes。\n"
        f"节目单候选: {programs_text}\n"
        f"演员候选: {performers_text}\n"
        f"片段开始: {seconds_to_hhmmss(segment.start)}\n"
        f"片段结束: {seconds_to_hhmmss(segment.end)}\n"
        f"片段逐字稿: {transcript}\n"
    )


def ollama_generate(base_url: str, model: str, prompt: str, timeout: int) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/api/generate"
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    content = body.get("response", "{}")
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response is not a JSON object")
    return parsed


def enrich_segments(
    segments: list[Segment],
    programs: list[dict[str, str]],
    performers: list[dict[str, str]],
    ollama_url: str | None,
    ollama_model: str | None,
    timeout: int,
) -> None:
    for segment in segments:
        if not segment.transcript:
            segment.guessed_title = f"片段_{segment.index:03d}"
            segment.guessed_performers = "待确认"
            segment.notes = "无逐字稿，未调用模型"
            continue
        if not ollama_url or not ollama_model:
            segment.guessed_title = first_sentence_title(segment.transcript, segment.index)
            segment.guessed_performers = "待确认"
            segment.notes = "未配置 Ollama，使用规则标题"
            continue
        prompt = build_prompt(segment, programs, performers)
        try:
            result = ollama_generate(ollama_url, ollama_model, prompt, timeout)
            segment.guessed_title = str(result.get("title", "")).strip() or first_sentence_title(
                segment.transcript, segment.index
            )
            segment.guessed_performers = str(result.get("performers", "")).strip() or "待确认"
            segment.notes = str(result.get("notes", "")).strip() or "LLM 标注"
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            segment.guessed_title = first_sentence_title(segment.transcript, segment.index)
            segment.guessed_performers = "待确认"
            segment.notes = f"Ollama 调用失败: {exc}"


def first_sentence_title(text: str, index: int) -> str:
    snippet = re.split(r"[。！？!?]", text, maxsplit=1)[0].strip()
    if not snippet:
        return f"片段_{index:03d}"
    return snippet[:40]


def build_video_filter(clip_mode: str, clip_width: int, clip_height: int) -> str | None:
    if clip_mode == "source":
        return None
    if clip_mode == "crop":
        return (
            f"scale={clip_width}:{clip_height}:force_original_aspect_ratio=increase,"
            f"crop={clip_width}:{clip_height}"
        )
    if clip_mode == "pad":
        return (
            f"scale={clip_width}:{clip_height}:force_original_aspect_ratio=decrease,"
            f"pad={clip_width}:{clip_height}:(ow-iw)/2:(oh-ih)/2:color=black"
        )
    raise ValueError(f"unsupported clip mode: {clip_mode}")


def write_outputs(
    out_dir: Path,
    video_path: Path,
    segments: list[Segment],
    clip_mode: str,
    clip_width: int,
    clip_height: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "segments.json"
    csv_path = out_dir / "review.csv"
    sh_path = out_dir / "cut_clips.sh"

    json_path.write_text(json.dumps([asdict(seg) for seg in segments], ensure_ascii=False, indent=2))

    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "index",
                "start",
                "end",
                "duration",
                "guessed_title",
                "guessed_performers",
                "source",
                "notes",
                "transcript",
            ],
        )
        writer.writeheader()
        for segment in segments:
            writer.writerow(asdict(segment))

    lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    clips_dir = out_dir / "clips"
    video_filter = build_video_filter(clip_mode, clip_width, clip_height)
    lines.append(f"mkdir -p {shlex.quote(str(clips_dir))}")
    for segment in segments:
        safe_name = sanitize_filename(f"{segment.index:03d}_{segment.guessed_title}_{segment.guessed_performers}")
        clip_path = clips_dir / f"{safe_name}.mp4"
        cmd_parts = [
            "ffmpeg -y",
            f"-ss {segment.start:.3f} -to {segment.end:.3f}",
            f"-i {shlex.quote(str(video_path))}",
        ]
        if video_filter:
            cmd_parts.append(f"-vf {shlex.quote(video_filter)}")
        cmd_parts.append("-c:v libx264 -c:a aac")
        cmd_parts.append(shlex.quote(str(clip_path)))
        lines.append(" ".join(cmd_parts))
    sh_path.write_text("\n".join(lines) + "\n")
    sh_path.chmod(0o755)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Video auto splitter V1")
    parser.add_argument("--video", required=True, help="Source video path")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--transcript-json", help="Transcript JSON with start/end/text items")
    parser.add_argument(
        "--transcribe-engine",
        default="auto",
        choices=["auto", "none", "whisper", "mlx_whisper", "external"],
        help="How to obtain transcript when --transcript-json is not provided",
    )
    parser.add_argument(
        "--transcribe-command",
        help="External ASR command template. Use placeholders {input} {output} {model} {language}",
    )
    parser.add_argument("--transcribe-model", default="large-v3", help="ASR model name")
    parser.add_argument("--transcribe-language", default="zh", help="ASR language code")
    parser.add_argument("--programs-csv", help="Programs CSV")
    parser.add_argument("--performers-csv", help="Performers CSV")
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
    parser.add_argument("--llm-timeout", type=int, default=120, help="LLM request timeout seconds")
    parser.add_argument("--min-silence", type=float, default=1.5, help="Minimum silence duration in seconds")
    parser.add_argument("--silence-noise", default="-32dB", help="Silence threshold")
    parser.add_argument("--min-segment", type=float, default=20.0, help="Minimum segment duration")
    parser.add_argument("--max-segment", type=float, default=900.0, help="Maximum segment duration before hard split")
    parser.add_argument(
        "--clip-mode",
        default="crop",
        choices=["crop", "pad", "source"],
        help="Clip export layout: crop/pad to vertical canvas, or keep source aspect",
    )
    parser.add_argument("--clip-width", type=int, default=1080, help="Export clip width")
    parser.add_argument("--clip-height", type=int, default=1920, help="Export clip height")
    parser.add_argument("--skip-llm", action="store_true", help="Skip Ollama naming")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path = Path(args.video).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    if not video_path.exists():
        print(f"video not found: {video_path}", file=sys.stderr)
        return 1

    duration = ffprobe_duration(video_path)
    silence_events = detect_silences(video_path, args.silence_noise, args.min_silence)
    time_ranges = build_segments_from_silence(duration, silence_events, args.min_segment, args.max_segment)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        transcript_lines, transcript_source = prepare_transcript(args, out_dir, video_path)
    except (FileNotFoundError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"transcription error: {exc}", file=sys.stderr)
        return 1
    programs = load_csv_rows(Path(args.programs_csv).expanduser()) if args.programs_csv else []
    performers = load_csv_rows(Path(args.performers_csv).expanduser()) if args.performers_csv else []

    segments: list[Segment] = []
    for index, (start, end, source) in enumerate(time_ranges, start=1):
        transcript = collect_transcript(transcript_lines, start, end)
        segments.append(
            Segment(
                index=index,
                start=round(start, 3),
                end=round(end, 3),
                duration=round(end - start, 3),
                transcript=transcript,
                guessed_title="",
                guessed_performers="",
                source=source,
                notes="",
            )
        )

    enrich_segments(
        segments,
        programs,
        performers,
        None if args.skip_llm else args.ollama_url,
        None if args.skip_llm else args.ollama_model,
        args.llm_timeout,
    )
    write_outputs(out_dir, video_path, segments, args.clip_mode, args.clip_width, args.clip_height)

    print(f"video: {video_path}")
    print(f"duration: {seconds_to_hhmmss(duration)}")
    print(f"segments: {len(segments)}")
    print(f"transcript: {transcript_source}")
    print(f"outputs: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
