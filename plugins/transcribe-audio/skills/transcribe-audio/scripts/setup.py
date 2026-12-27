#!/usr/bin/env python3
# transcribe-audio: https://github.com/issamalshamaly/claude-transcribe-audio
# Copyright (c) 2026 issamalshamaly. MIT License: keep this notice and the LICENSE file
# in every copy or substantial portion of this file.
"""One-time setup for transcribe.py: a private Python environment and the speech model.

    python3 setup.py --check     say what is missing, change nothing
    python3 setup.py             install it (safe to run again)

Downloads about 2 GB on a computer without an NVIDIA GPU and about 5 GB with one.
Everything goes into the folder printed by --check and the Hugging Face cache; no
administrator rights are needed and the system Python is not touched.
"""
import argparse
import os
import shutil
import subprocess
import sys

from transcribe import default_model, has_gpu, home_dir, venv_python

# PyAV 19 removed an argument that faster-whisper 1.2.1 still passes.
PACKAGES = ["faster-whisper==1.2.1", "av<19"]
GPU_PACKAGES = ["nvidia-cublas-cu12", "nvidia-cudnn-cu12>=9,<10"]
FETCH = "import sys; from faster_whisper import download_model as d; " \
        "d(sys.argv[1], local_files_only=sys.argv[2] == 'check')"


def works(*command):
    try:
        return subprocess.run([str(c) for c in command], capture_output=True).returncode == 0
    except OSError:
        return False


def run(*command):
    print("+ " + " ".join(str(c) for c in command), flush=True)
    subprocess.run([str(c) for c in command], check=True)


def create_environment(folder):
    if shutil.which("uv"):
        run("uv", "venv", "--allow-existing", "--python", "3.12", folder)
        return ["uv", "pip", "install", "--python", venv_python()]
    if sys.version_info < (3, 9):
        sys.exit("Python 3.9 or newer is needed (or install uv: https://docs.astral.sh/uv/).")
    try:
        run(sys.executable, "-m", "venv", folder)
    except subprocess.CalledProcessError:
        sys.exit("Python could not create an environment. On Debian or Ubuntu: "
                 "sudo apt install python3-venv. Or install uv: https://docs.astral.sh/uv/")
    return [venv_python(), "-m", "pip", "install"]


def main():
    parser = argparse.ArgumentParser(description="One-time setup for transcribe.py.")
    parser.add_argument("--check", action="store_true", help="report only, change nothing")
    parser.add_argument("--model", default=None, help="model to download (default: by hardware)")
    args = parser.parse_args()

    model = args.model or default_model()
    folder = home_dir() / "venv"
    python = venv_python()
    engine = works(python, "-c", "import faster_whisper")
    downloaded = engine and works(python, "-c", FETCH, model, "check")

    print("NVIDIA GPU:  " + ("yes" if has_gpu() else "no, the CPU will be used"))
    print("environment: %s (%s)" % (folder, "ready" if engine else "missing"))
    print("model:       %s (%s)" % (model, "ready" if downloaded else "missing"))
    if engine and downloaded:
        print("READY")
        return
    if args.check:
        sys.exit(3)

    try:
        if not engine:
            folder.parent.mkdir(parents=True, exist_ok=True)
            install = create_environment(folder)
            run(*install, *PACKAGES, *(GPU_PACKAGES if has_gpu() else []))
        if not downloaded:
            print("Downloading the model %s ..." % model, flush=True)
            run(python, "-c", FETCH, model, "download")
    except subprocess.CalledProcessError as error:
        sys.exit("Setup stopped: the command above failed (exit %d)." % error.returncode)
    print("READY")


if __name__ == "__main__":
    os.environ.pop("HF_HUB_OFFLINE", None)
    main()
