"""Assemble the portable Windows x64 build from local Windows packages."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


WINDOWS = Path(__file__).resolve().parent
ROOT = WINDOWS.parent
APP_FILES = (
    "WorkerEXP_Qt.py",
    "cut_review.py",
    "panorama_overview.py",
    "release_check.py",
    "report_generator.py",
    "word_protocol.py",
    "protocol_template.docx",
    "ui_theme.py",
    "work_records.py",
    "04_digit_model/best.pt",
    "04_digit_model/ocr_weights/craft_mlt_25k.pth",
    "04_digit_model/ocr_weights/english_g2.pth",
    "08_defect_model/best.pt",
    "fonts/GolosText-Bold.ttf",
    "fonts/GolosText-SemiBold.ttf",
    "fonts/GolosText-Regular.ttf",
    "fonts/OFL.txt",
)


def copy_files(names, destination):
    for name in names:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)


def archive_directory(directory, target):
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=3) as output:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                output.write(path, path.relative_to(directory.parent))


def trim_runtime(site_packages):
    # The Windows wheels include static linker inputs for compiling extensions.
    # Inference uses the DLLs from the same directory.
    for library in (site_packages / "torch" / "lib").glob("*.lib"):
        library.unlink()


def build_release(args, bundle):
    copy_files(APP_FILES, bundle)
    for name in ("windows_entry.py", "START.txt"):
        shutil.copy2(WINDOWS / name, bundle)
    runtime = bundle / "runtime"
    runtime.mkdir()
    with ZipFile(args.runtime_zip) as embedded:
        embedded.extractall(runtime)
    (runtime / "python312._pth").write_text(
        "python312.zip\n.\nLib\\site-packages\n..\nimport site\n", encoding="ascii"
    )
    site_packages = runtime / "Lib" / "site-packages"
    subprocess.run([
        sys.executable, "-m", "pip", "install", "--no-compile", "--no-deps",
        "--no-index", "--find-links", str(args.wheelhouse.resolve()),
        "--platform", "win_amd64", "--python-version", "3.12",
        "--implementation", "cp", "--only-binary=:all:",
        "--target", str(site_packages),
        "-r", str(WINDOWS / "requirements-windows.txt"),
    ], check=True)
    for library in (site_packages / "PySide6").glob("msvcp140*.dll"):
        shutil.copy2(library, runtime)
    trim_runtime(site_packages)
    subprocess.run([
        args.cc, "-municode", "-mwindows", "-Os", "-s",
        str(WINDOWS / "launcher.c"), "-o", str(bundle / "WorkerEXP.exe"),
    ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-zip", type=Path, required=True)
    parser.add_argument("--wheelhouse", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cc", default="x86_64-w64-mingw32-gcc")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as stage:
        root = Path(stage).resolve()
        bundle = root / "WorkerEXP"
        build_release(args, bundle)
        source = root / "WorkerEXP_Sources"
        copy_files((*APP_FILES, "test_roadmap.py", "test_redesign_full.py"), source)
        copy_files((
            "windows/README.md", "windows/START.txt", "windows/build_windows.py",
            "windows/launcher.c", "windows/windows_entry.py", "windows/requirements-windows.txt",
            "windows/setup_windows.cmd", "windows/run_windows.cmd",
        ), source)
        archives = (
            (bundle, "WorkerEXP_Windows_x64.zip"),
            (source, "WorkerEXP_Windows_Sources.zip"),
        )
        for directory, name in archives:
            archive_directory(directory, root / name)
        for _, name in archives:
            (root / name).replace(args.output / name)


if __name__ == "__main__":
    main()
