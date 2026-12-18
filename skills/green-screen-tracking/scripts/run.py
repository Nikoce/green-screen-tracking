"""Check or set up the local runtime, then delegate to screen.py."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / ".cache" / "green-screen-tracking" / "venv"
PYTHON = ROOT / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def available(executable):
    if not Path(executable).is_file():
        return False
    try:
        result = subprocess.run(
            [str(executable), "-I", "-B", "-c",
             "import cv2,numpy,sys;sys.exit(sys.version_info < (3,10))"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
        return result.returncode == 0
    except OSError:
        return False


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("Use Python 3.10 or newer.")
    args = sys.argv[1:]
    for command in ("ffmpeg", "ffprobe"):
        if not shutil.which(command):
            raise SystemExit(f"Missing {command}. Install FFmpeg including ffprobe and add it to PATH.")
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"])
    if b" libx264 " not in encoders:
        raise SystemExit("Install a build of FFmpeg with the libx264 encoder.")
    if args == ["--setup"]:
        if not available(PYTHON):
            if ROOT.exists() and not (ROOT / "pyvenv.cfg").is_file():
                raise SystemExit(f"Refusing to change a non-venv directory: {ROOT}")
            if not PYTHON.exists():
                venv.create(ROOT, with_pip=True)
            subprocess.run([str(PYTHON), "-I", "-m", "pip", "install", "--only-binary=:all:",
                            "-r", str(HERE / "requirements.txt")], check=True)
    exe = next((p for p in (PYTHON, sys.executable) if available(p)), None)
    if not exe:
        raise SystemExit("Missing OpenCV or NumPy. Run this script with --setup to create a private environment.")
    if args in (["--setup"], ["--check"]):
        print("Ready: Python, OpenCV, NumPy, FFmpeg (libx264), ffprobe")
        return
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    raise SystemExit(subprocess.call([str(exe), str(HERE / "screen.py"), *args], env=env))


if __name__ == "__main__":
    main()
