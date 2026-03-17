#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model")
    parser.add_argument("--language")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"start": 0.0, "end": 2.2, "text": "开场介绍，欢迎来到文艺晚会。"},
        {"start": 3.0, "end": 5.5, "text": "下面请欣赏朗诵《少年中国说》，朗诵者王强 张敏。"},
        {"start": 7.0, "end": 9.5, "text": "接下来是女声独唱《如愿》，演唱李娜。"},
    ]
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
