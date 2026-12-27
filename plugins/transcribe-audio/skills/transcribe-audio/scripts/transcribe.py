#!/usr/bin/env python3
# transcribe-audio: https://github.com/issamalshamaly/claude-transcribe-audio
# Copyright (c) 2026 issamalshamaly. MIT License: keep this notice and the LICENSE file
# in every copy or substantial portion of this file.
"""Turn recorded audio or video into text, on this machine, with faster-whisper.

    python3 transcribe.py note.ogg
    python3 transcribe.py voice-notes/ --out texts/
    python3 transcribe.py call.m4a --language ar --words "Moyasar, NearPay"

The text goes to stdout, progress and errors to stderr. This script never uses the
network: setup.py installs the engine and downloads the model once.

Exit codes: 0 all done, 1 a file failed, 2 wrong arguments, 3 setup is needed.
"""
import argparse
import ctypes
import glob
import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".ogg", ".oga", ".opus", ".flac", ".aac", ".wma", ".amr",
    ".3gp", ".aiff", ".aif", ".caf", ".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi",
}
GPU_MODEL = "large-v3"
CPU_MODEL = "large-v3-turbo"  # close to large-v3 in quality, several times faster on a CPU
NEEDS_SETUP = 3
SAMPLE_RATE = 16000
# Whisper sometimes writes a few words for a 30-second window and skips the rest, more often when
# it is given --words. Normal speech measured 4 or more characters a second; skipped windows 0.5.
THIN_TEXT = 2  # characters per second of speech
THIN_SPEECH = 5  # seconds of speech; shorter stretches are not worth a second look
WHATSAPP_TIME = re.compile(
    r"(\d{4}-\d\d-\d\d) at (\d{1,2})\.(\d\d)\.(\d\d)\d*(?:\s*([AP]M))?", re.IGNORECASE
)


def say(message):
    print(message, file=sys.stderr, flush=True)


# ---- environment (shared with setup.py) ----
def home_dir():
    """Where setup.py puts the Python environment."""
    if os.environ.get("TRANSCRIBE_AUDIO_HOME"):
        return Path(os.environ["TRANSCRIBE_AUDIO_HOME"]).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "transcribe-audio"


def venv_python():
    sub = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return home_dir().joinpath("venv", *sub)


def has_gpu():
    """NVIDIA on 64-bit Linux (WSL included), the one place pip supplies the CUDA libraries."""
    if not sys.platform.startswith("linux") or platform.machine() != "x86_64":
        return False
    if not shutil.which("nvidia-smi"):
        return False
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.returncode == 0 and "GPU" in out.stdout


def default_model():
    return os.environ.get("TRANSCRIBE_AUDIO_MODEL") or (GPU_MODEL if has_gpu() else CPU_MODEL)


def need_setup(reason, options=""):
    say("SETUP NEEDED: " + reason)
    say('Run: python3 "%s"%s' % (Path(__file__).resolve().with_name("setup.py"), options))
    sys.exit(NEEDS_SETUP)


def enter_environment():
    """Restart with the Python that has faster-whisper, unless this one has it."""
    if importlib.util.find_spec("faster_whisper"):
        return
    python = venv_python()
    if not python.exists() or os.environ.get("_TRANSCRIBE_AUDIO_CHILD"):
        need_setup("the speech engine (faster-whisper) is not installed.")
    env = dict(os.environ, _TRANSCRIBE_AUDIO_CHILD="1")
    command = [str(python), str(Path(__file__).resolve()), *sys.argv[1:]]
    if os.name == "nt":
        sys.exit(subprocess.run(command, env=env).returncode)
    os.execve(command[0], command, env)


def preload_cuda_libs():
    """Load the CUDA libraries from the pip wheels, where the system loader does not look."""
    for folder in sys.path:
        for pattern in ("cublas/lib/libcublasLt.so.12", "cublas/lib/libcublas.so.12",
                        "cudnn/lib/libcudnn.so.9"):
            for lib in glob.glob(os.path.join(folder, "nvidia", pattern)):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


# ---- input files ----
def recorded_at(path):
    """When a voice note was sent. WhatsApp names do not sort by time (1.17 PM before 12.11 PM)."""
    match = WHATSAPP_TIME.search(path.name)
    if match:
        day, hour, minute, second, half = match.groups()
        hour = int(hour)
        if half:
            hour = hour % 12 + (12 if half.upper() == "PM" else 0)
        try:
            return datetime.strptime(
                "%s %02d:%s:%s" % (day, hour, minute, second), "%Y-%m-%d %H:%M:%S"
            ).timestamp()
        except ValueError:
            pass
    return path.stat().st_mtime


def collect(inputs):
    files = []
    for item in inputs:
        path = Path(item).expanduser()
        if path.is_dir():
            found = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS]
            if not found:
                say("No audio files in " + str(path))
            files += sorted(found, key=lambda p: (recorded_at(p), p.name))
        elif path.is_file():
            files.append(path)
        else:
            say("Not found: " + str(path))
            sys.exit(2)
    return list(dict.fromkeys(files))


def output_paths(files, out_dir):
    """note.ogg -> note.txt, or note.ogg.txt when two inputs share the name 'note'."""
    stems = [f.stem for f in files]
    return {f: out_dir / ((f.name if stems.count(f.stem) > 1 else f.stem) + ".txt") for f in files}


# ---- work ----
def clock(seconds):
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    return ("%d:%02d:%02d" % (hours, rest // 60, rest % 60)) if hours else (
        "%d:%02d" % (rest // 60, rest % 60))


class Engine:
    """Loads the model on first use and moves to the CPU when the GPU cannot do the job."""

    def __init__(self, name, device):
        self.name = name
        self.plans = [("cpu", "int8")]
        if device != "cpu" and has_gpu():
            self.plans = [("cuda", "auto"), ("cuda", "int8_float16")] + self.plans
        self.model = None

    def load(self):
        from faster_whisper import WhisperModel
        from huggingface_hub.errors import LocalEntryNotFoundError

        device, compute = self.plans[0]
        try:
            self.model = WhisperModel(
                self.name, device=device, compute_type=compute, local_files_only=True)
        except LocalEntryNotFoundError:
            need_setup("the model %s is not downloaded." % self.name, " --model " + self.name)
        say("model %s on %s" % (self.name, device))

    def run(self, path, args):
        while True:
            try:
                if self.model is None:
                    self.load()
                return self.transcribe(path, args)
            except RuntimeError as error:  # no GPU memory, or a CUDA library is missing
                if self.plans[0][0] != "cuda":
                    raise
                say("GPU problem (%s), trying the next option" % str(error).splitlines()[0])
                self.model = None
                self.plans.pop(0)

    def transcribe(self, path, args):
        from faster_whisper.audio import decode_audio

        audio = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
        found, info = self.model.transcribe(
            audio, language=args.language, hotwords=args.words, vad_filter=True)
        segments, reported = [], 0
        for segment in found:
            segments.append((segment.start, segment.end, segment.text.strip()))
            if segment.end - reported >= 300:
                reported = segment.end
                say("  %s of %s" % (clock(segment.end), clock(info.duration)))
        lines = [
            "[%s] %s" % (clock(start), text) if args.timestamps else text
            for start, _, text in self.fill_skipped(audio, segments, info) if text
        ]
        guessed = "" if args.language else " %d%%" % round(info.language_probability * 100)
        return "\n".join(lines), "%s, %s%s" % (clock(info.duration), info.language, guessed)

    def fill_skipped(self, audio, segments, info):
        """Redo, without hints, each part that has speech but almost no text."""
        from faster_whisper.vad import get_speech_timestamps

        speech = [(c["start"] / SAMPLE_RATE, c["end"] / SAMPLE_RATE)
                  for c in get_speech_timestamps(audio)]

        def thin(start, end, written):
            spoken = sum(max(0, min(end, e) - max(start, s)) for s, e in speech)
            return spoken >= THIN_SPEECH and written < THIN_TEXT * spoken

        def letters(parts):
            return sum(len(text) for _, _, text in parts)

        result = []
        segments = [(0.0, 0.0, "")] + segments
        following = [start for start, _, _ in segments[1:]] + [info.duration]
        for (start, end, text), after in zip(segments, following):
            # The lost speech is inside the segment, or in the gap before the next one.
            if not thin(start, end, len(text)) and not thin(end, after, 0):
                result.append((start, end, text))
                continue
            part = audio[int(start * SAMPLE_RATE):int(after * SAMPLE_RATE)]
            best = [(start, end, text)]
            for beam in (5, 1):  # the simpler search recovers parts where the wider one gives up
                again, _ = self.model.transcribe(
                    part, language=info.language, beam_size=beam, vad_filter=True)
                again = [(start + s.start, start + s.end, s.text.strip()) for s in again]
                best = max(best, again, key=letters)
                if not thin(start, after, letters(best)):
                    break
            else:
                say("  CHECK %s to %s: speech or noise with almost no text"
                    % (clock(start), clock(after)))
            result += best
        return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Turn recorded audio or video into text on this machine.")
    parser.add_argument("inputs", nargs="+", metavar="FILE_OR_FOLDER")
    parser.add_argument("--language", default=os.environ.get("TRANSCRIBE_AUDIO_LANGUAGE") or None,
                        help="language code such as ar or en (default: detect it per file)")
    parser.add_argument("--words", help="names and terms likely to be said, comma separated")
    parser.add_argument("--timestamps", action="store_true", help="start each line with its time")
    parser.add_argument("--out", type=Path, metavar="FOLDER",
                        help="also save one .txt per file; a saved text is reused next time")
    parser.add_argument("--force", action="store_true", help="with --out, transcribe again")
    parser.add_argument("--model", help="Whisper model (default: %s with an NVIDIA GPU, else %s)"
                                        % (GPU_MODEL, CPU_MODEL))
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto")
    return parser.parse_args()


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    files = collect(args.inputs)
    if not files:
        sys.exit(2)
    enter_environment()
    os.environ["HF_HUB_OFFLINE"] = "1"  # must be set before huggingface_hub is imported
    preload_cuda_libs()

    targets = {}
    if args.out:
        args.out = args.out.expanduser()
        args.out.mkdir(parents=True, exist_ok=True)
        targets = output_paths(files, args.out)
    engine = Engine(args.model or default_model(), args.device)
    failed = []
    for number, path in enumerate(files, 1):
        target = targets.get(path)
        if (target and not args.force and target.exists()
                and target.stat().st_mtime >= path.stat().st_mtime):
            print("=== %s (saved text) ===\n%s\n" % (path.name, target.read_text("utf-8").strip()),
                  flush=True)
            continue
        say("[%d/%d] %s" % (number, len(files), path.name))
        try:
            text, about = engine.run(path, args)
        except Exception as error:  # one broken file must not stop the others
            say("  FAILED: %s: %s" % (type(error).__name__, error))
            failed.append(path.name)
            continue
        print("=== %s (%s) ===\n%s\n" % (path.name, about, text or "[no speech found]"), flush=True)
        if target:
            part = target.with_name(target.name + ".part")  # never leave half a text behind
            part.write_text(text + "\n", encoding="utf-8")
            part.replace(target)
    if failed:
        say("%d of %d failed: %s" % (len(failed), len(files), ", ".join(failed)))
        sys.exit(1)


if __name__ == "__main__":
    main()
