#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from faster_whisper import WhisperModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe media with faster-whisper")
    parser.add_argument("--input", required=True, help="Input audio/video path")
    parser.add_argument("--output", required=True, help="Output transcript JSON path")
    parser.add_argument("--model", default="large-v3", help="Whisper model name")
    parser.add_argument("--language", default="zh", help="Language code")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device",
    )
    parser.add_argument(
        "--compute-type",
        default="auto",
        help="faster-whisper compute type, e.g. float16/int8/auto",
    )
    parser.add_argument("--beam-size", type=int, default=5, help="Beam size")
    parser.add_argument("--vad-filter", action="store_true", help="Enable built-in VAD filter")
    parser.add_argument(
        "--word-timestamps",
        action="store_true",
        help="Include word timestamps in output",
    )
    return parser.parse_args()


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def resolve_compute_type(device: str, compute_type: str) -> str:
    if compute_type != "auto":
        return compute_type
    return "float16" if device == "cuda" else "int8"


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    compute_type = resolve_compute_type(device, args.compute_type)
    model = WhisperModel(args.model, device=device, compute_type=compute_type)

    segments, info = model.transcribe(
        str(input_path),
        language=args.language,
        beam_size=args.beam_size,
        vad_filter=args.vad_filter,
        word_timestamps=args.word_timestamps,
    )

    payload = {
        "meta": {
            "input": str(input_path),
            "model": args.model,
            "language": args.language,
            "device": device,
            "compute_type": compute_type,
            "duration": getattr(info, "duration", None),
            "duration_after_vad": getattr(info, "duration_after_vad", None),
        },
        "segments": [],
    }

    for segment in segments:
        row = {
            "start": round(float(segment.start), 3),
            "end": round(float(segment.end), 3),
            "text": segment.text.strip(),
        }
        if args.word_timestamps:
            row["words"] = [
                {
                    "start": round(float(word.start), 3) if word.start is not None else None,
                    "end": round(float(word.end), 3) if word.end is not None else None,
                    "word": word.word,
                    "probability": round(float(word.probability), 4) if word.probability is not None else None,
                }
                for word in (segment.words or [])
            ]
        payload["segments"].append(row)

    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"transcript written: {output_path}")
    print(f"segments: {len(payload['segments'])}")
    print(f"device: {device}")
    print(f"compute_type: {compute_type}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
