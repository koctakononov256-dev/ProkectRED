"""Remove build, test and unused language assets from a staged inference bundle."""
from pathlib import Path
import shutil
import subprocess
import sys


def trim(bundle):
    bundle = Path(bundle).resolve()
    core = bundle / '_internal'
    if not (bundle / 'WorkerEXP').is_file() or not (core / 'torch/lib/libtorch_cpu.so').is_file():
        raise ValueError('Укажите каталог собранного WorkerEXP с библиотеками в _internal.')

    for name in ('torch/test', 'polars', '_polars_runtime_32', 'uvloop'):
        path = core / name
        if path.is_dir():
            shutil.rmtree(path)
    for pattern in ('test_*', '*Test', 'protoc', 'protoc-*', 'script_module_v4.ptl'):
        for path in (core / 'torch/bin').glob(pattern):
            if path.is_file():
                path.unlink()
    # WorkerEXP uses EasyOCR's English digit recognizer with an explicit digit allowlist.
    for path in (core / 'easyocr/character').glob('*.txt'):
        if path.name != 'en_char.txt':
            path.unlink()

    strip = shutil.which('strip')
    if strip:
        for name in ('libtorch_cpu.so', 'libtorch_python.so'):
            path = core / 'torch/lib' / name
            if path.is_file():
                subprocess.run([strip, '--strip-unneeded', str(path)], check=True)


if __name__ == '__main__':
    trim(sys.argv[1])
