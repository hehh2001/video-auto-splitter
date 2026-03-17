# Video Auto Splitter

Video Auto Splitter is a lightweight pipeline for turning long-form stage-event recordings into candidate short clips.

It combines silence-based segmentation, optional ASR transcripts, optional program metadata, and optional LLM labeling to generate review files and batch clip export scripts.

## Target host

Recommended baseline on the machine that will actually run the pipeline:

- Linux x86_64
- Python 3.10+
- `ffmpeg` and `ffprobe` in `PATH`
- 16 GB RAM minimum
- NVIDIA GPU recommended for ASR acceleration
- network access to your Ollama endpoint if LLM naming is enabled

Works in two modes:

- CPU mode: usable for testing and small jobs, slower transcription
- GPU mode: recommended for production, especially long gala videos

What it does:
- uses `ffmpeg` silence detection to create candidate clip boundaries
- reads an optional transcript JSON
- can auto-generate `transcript.json` with the bundled `faster-whisper` script
- can also use `whisper` or `mlx_whisper` if those CLIs already exist on the host
- can also call a custom external ASR command
- reads optional `programs.csv` and `performers.csv`
- asks Ollama to name each segment and guess performers
- writes `segments.json`, `review.csv`, and `cut_clips.sh`
- exports clips for phone vertical format by default: `1080x1920`, `9:16`

What it does not do yet:
- face recognition
- speaker diarization
- OCR from stage overlays

## System dependencies

Ubuntu/Debian example:

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-pip ffmpeg
```

Check the binaries:

```bash
python3 --version
ffmpeg -version
ffprobe -version
```

Optional but recommended for NVIDIA GPU hosts:

- install a working NVIDIA driver
- make sure `nvidia-smi` works
- if running inside Docker later, install NVIDIA Container Toolkit separately

Quick GPU check:

```bash
nvidia-smi
```

## Python environment

Recommended setup:

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install -r requirements.txt
```

If the host has no GPU, the same install still works, but ASR will run on CPU.

## LLM endpoint

The pipeline can label segments through Ollama. By default it uses:

```text
http://127.0.0.1:11434
model: qwen2.5:14b
```

Override them when needed:

```bash
python3 pipeline.py \
  --video /path/to/gala.mp4 \
  --out-dir /path/to/output \
  --ollama-url http://YOUR_HOST:11434 \
  --ollama-model qwen2.5:14b
```

Disable LLM naming entirely:

```bash
python3 pipeline.py \
  --video /path/to/gala.mp4 \
  --out-dir /path/to/output \
  --skip-llm
```

## Input files

Transcript JSON:

```json
[
  {"start": 12.3, "end": 18.7, "text": "下面请欣赏女声独唱《如愿》 演唱 李娜"},
  {"start": 20.0, "end": 25.1, "text": "谢谢大家"}
]
```

Programs CSV:

```csv
title,category,performers
如愿,独唱,李娜
少年中国说,朗诵,王强;张敏
```

Performers CSV:

```csv
name,role,notes
李娜,演唱,女声独唱
王强,朗诵,男声
张敏,朗诵,女声
```

## Run

Minimal deployment on the target host:

```bash
git clone <your-repo-or-copy-files>
cd video-auto-splitter
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install -r requirements.txt
```

Or use the bootstrap script after copying the project into the app directory:

```bash
chmod +x bootstrap.sh
./bootstrap.sh /data/video-auto-splitter/app /data/video-auto-splitter
```

Run with an existing transcript:

```bash
python3 pipeline.py \
  --video /path/to/gala.mp4 \
  --out-dir /path/to/output \
  --transcript-json /path/to/transcript.json \
  --programs-csv /path/to/programs.csv \
  --performers-csv /path/to/performers.csv
```

Auto-transcribe with the bundled `faster-whisper` script:

```bash
python3 pipeline.py \
  --video /path/to/gala.mp4 \
  --out-dir /path/to/output \
  --programs-csv /path/to/programs.csv \
  --performers-csv /path/to/performers.csv
```

Force the bundled ASR script explicitly:

```bash
python3 pipeline.py \
  --video /path/to/gala.mp4 \
  --out-dir /path/to/output \
  --transcribe-engine external \
  --transcribe-command 'python3 tools/asr_faster_whisper.py --input {input} --output {output} --model {model} --language {language}'
```

Use a custom ASR command:

```bash
python3 pipeline.py \
  --video /path/to/gala.mp4 \
  --out-dir /path/to/output \
  --transcribe-engine external \
  --transcribe-command 'python3 tools/asr.py --input {input} --output {output} --model {model} --language {language}'
```

Skip Ollama naming:

```bash
python3 pipeline.py \
  --video /path/to/gala.mp4 \
  --out-dir /path/to/output \
  --skip-llm
```

## Output

- `transcript.json`: generated transcript when auto ASR is used
- `segments.json`: structured segment metadata
- `review.csv`: quick manual review table
- `cut_clips.sh`: batch ffmpeg export script, defaulting to vertical `9:16`

Typical output layout:

```text
output/
  transcript.json
  segments.json
  review.csv
  cut_clips.sh
  clips/
```

## ASR notes

- If `--transcript-json` is passed, the pipeline uses that file directly.
- If not, `pipeline.py` will first look for `mlx_whisper` or `whisper`.
- If neither exists, it will automatically fall back to `tools/asr_faster_whisper.py`.
- If you want to override that, pass `--transcribe-command`.
- The bundled ASR script auto-selects `cuda` when available, otherwise `cpu`.
- Default ASR model is `large-v3`.
- On GPU hosts, `large-v3` is the recommended starting point.
- On CPU-only hosts, you may want to reduce model size for speed by passing `--transcribe-model medium` or `small`.
- The bundled ASR script writes this structure:

```json
{
  "meta": {"model": "large-v3", "language": "zh"},
  "segments": [
    {"start": 12.3, "end": 18.7, "text": "下面请欣赏女声独唱《如愿》 演唱 李娜"}
  ]
}
```

- External ASR commands must write JSON in this shape:

```json
[
  {"start": 12.3, "end": 18.7, "text": "下面请欣赏女声独唱《如愿》 演唱 李娜"}
]
```

## Production notes

- This project now defaults to vertical short-video export: `1080x1920`, `9:16`.
- Default clip mode is `crop`, which center-crops landscape stage footage into a mobile frame.
- If you want to preserve the full stage frame, use `--clip-mode pad` and accept black bars.
- If you want original aspect ratio, use `--clip-mode source`.
- Keep original media and output on a fast local disk or SSD.
- Long gala videos should be processed one file at a time at first, until you confirm GPU memory and throughput.
- `review.csv` is the main manual QA file. Use it to verify cut points, titles, and performer guesses before bulk export.
- If your event has a program sheet, feed it through `programs.csv`; otherwise performer/title guessing will be weaker.
- If your Ollama endpoint is remote, verify connectivity before starting long jobs.

Quick connectivity check for Ollama:

```bash
curl http://127.0.0.1:11434/api/tags
```

Vertical export examples:

```bash
python3 pipeline.py \
  --video /path/to/gala.mp4 \
  --out-dir /path/to/output \
  --clip-mode crop \
  --clip-width 1080 \
  --clip-height 1920
```

Keep full frame with black bars:

```bash
python3 pipeline.py \
  --video /path/to/gala.mp4 \
  --out-dir /path/to/output \
  --clip-mode pad
```

## Automatic ingest

This project includes `ingest_watcher.py`, which watches an incoming directory and automatically runs `pipeline.py` for each completed media file.

Recommended directory layout on the target host:

```text
/data/video-auto-splitter/
  incoming/
  working/
  done/
  failed/
  output/
  metadata/
```

Suggested mapping:

- `incoming/`: vmix recording directory, or remote upload landing directory
- `working/`: a file is moved here once claimed by the watcher
- `done/`: original source files after successful processing
- `failed/`: original source files after failed processing
- `output/`: one output folder per source media
- `metadata/`: `programs.csv` and `performers.csv`

### Why not split while uploading

Default behavior is: wait until the file is fully written and stable, then process it.

That is the correct default for both vmix recording and remote uploads:

- ffmpeg/ASR on a still-growing file is fragile
- transfer interruptions would produce partial transcripts and wrong cut points
- a fully closed file gives deterministic duration, silence detection, and export

So the watcher only starts when all of these are true:

- file extension looks like a real media file such as `.mp4` or `.mov`
- file age is older than `--min-age`
- file size and mtime stay unchanged for `--stable-cycles` scans

For remote uploads, the best practice is even stricter:

- upload to a temp suffix such as `.part` or `.tmp`
- rename to `.mp4` only after upload completes

The watcher already ignores temp suffixes like `.part`, `.tmp`, `.upload`, `.partial`.

### Start the watcher

```bash
python3 ingest_watcher.py \
  --watch-dir /data/video-auto-splitter/incoming \
  --work-dir /data/video-auto-splitter/working \
  --done-dir /data/video-auto-splitter/done \
  --failed-dir /data/video-auto-splitter/failed \
  --output-root /data/video-auto-splitter/output \
  --programs-csv /data/video-auto-splitter/metadata/programs.csv \
  --performers-csv /data/video-auto-splitter/metadata/performers.csv
```

What happens for each completed file:

- watcher claims the file by moving it from `incoming/` to `working/`
- it runs `pipeline.py`
- logs are written to `output/<media_name_timestamp>/pipeline.log`
- on success, the source file moves to `done/`
- on failure, the source file moves to `failed/`

### Run under systemd

The repository includes a ready template at `systemd/video-auto-splitter-ingest.service`.

Install it on the target host:

```bash
sudo cp systemd/video-auto-splitter-ingest.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now video-auto-splitter-ingest.service
```

Check status:

```bash
systemctl status video-auto-splitter-ingest.service
journalctl -u video-auto-splitter-ingest.service -f
```

Service template:

```ini
[Unit]
Description=Video Auto Splitter Ingest Watcher
After=network.target

[Service]
Type=simple
WorkingDirectory=/data/video-auto-splitter/app
ExecStart=/data/video-auto-splitter/app/.venv/bin/python ingest_watcher.py \
  --watch-dir /data/video-auto-splitter/incoming \
  --work-dir /data/video-auto-splitter/working \
  --done-dir /data/video-auto-splitter/done \
  --failed-dir /data/video-auto-splitter/failed \
  --output-root /data/video-auto-splitter/output \
  --programs-csv /data/video-auto-splitter/metadata/programs.csv \
  --performers-csv /data/video-auto-splitter/metadata/performers.csv
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

### vMix and remote upload recommendations

For vMix local recording:

- point vMix recording output to `incoming/`
- keep watcher `--min-age` at least `60`
- keep `--stable-cycles` at least `3`

For remote uploads:

- upload into `incoming/` with a temp suffix
- rename to final `.mp4` after transfer completes
- if the upload tool cannot rename atomically, increase `--min-age`

## Troubleshooting

- `video not found`
  Check the `--video` path and file permissions.
- `transcription error`
  Usually means ASR dependencies are missing, `ffmpeg` is absent, or the external ASR command failed.
- `Ollama 调用失败`
  The pipeline will still generate outputs, but titles will fall back to rule-based text.
- ASR too slow
  Confirm `nvidia-smi` works, or reduce `--transcribe-model`.
- Segment boundaries are rough
  Tune `--min-silence`, `--silence-noise`, `--min-segment`, and `--max-segment`.

## Recommended next step

Upgrade segmentation with:
- host speech rules
- applause detection
- scene detection
- OCR and performer matching

## Publishing Notes

This public repository is a sanitized build:

- no private hostnames or internal IP defaults
- no local absolute filesystem links
- no deployment credentials or operator-specific metadata
