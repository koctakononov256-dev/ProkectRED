#!/usr/bin/env bash
# Build on the oldest target РЕД ОС version. Activate a build environment with PyInstaller.
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
build_parent="${1:-$project_dir}"
build_dir="$(mktemp -d "$build_parent/workerexp-build.XXXXXX")"
build_python="${WORKEREXP_BUILD_PYTHON:-$project_dir/venv/bin/python}"
export PYINSTALLER_CONFIG_DIR="$build_dir/cache"

"$build_python" -m PyInstaller --noconfirm --onedir --windowed --name WorkerEXP \
    --specpath "$build_dir" --workpath "$build_dir/work" --distpath "$build_dir/dist" \
    --add-data "$project_dir/fonts:fonts" --add-data "$project_dir/protocol_template.docx:." --collect-data ultralytics --collect-data easyocr \
    --collect-binaries torchvision --exclude-module polars --exclude-module _polars_runtime_32 \
    --exclude-module uvloop "$project_dir/WorkerEXP_Qt.py"

bundle="$build_dir/dist/WorkerEXP"
vision_dir="$("$build_python" -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("torchvision").origin).parent)')"
mkdir -p "$bundle/_internal/torchvision"
cp "$vision_dir/"*.so "$bundle/_internal/torchvision/"
mkdir -p "$bundle/04_digit_model/ocr_weights" "$bundle/08_defect_model"
cp "$project_dir/04_digit_model/best.pt" "$bundle/04_digit_model/best.pt"
cp "$project_dir/08_defect_model/best.pt" "$bundle/08_defect_model/best.pt"
cp "$project_dir/04_digit_model/ocr_weights/"{craft_mlt_25k.pth,english_g2.pth} "$bundle/04_digit_model/ocr_weights/"
"$build_python" "$project_dir/trim_redos_bundle.py" "$bundle"
printf '%s\n' "$bundle"
