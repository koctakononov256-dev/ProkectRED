"""Show import and startup errors when launched through pythonw.exe."""

import ctypes
from pathlib import Path
import runpy
import traceback


if __name__ == "__main__":
    try:
        runpy.run_path(str(Path(__file__).with_name("WorkerEXP_Qt.py")), run_name="__main__")
    except Exception:
        details = traceback.format_exc()
        log_path = Path.home() / ".WorkerEXP-model-dev" / "windows-startup.log"
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(details, encoding="utf-8")
            details = f"{details.splitlines()[-1]}\n\nПодробности: {log_path}"
        except OSError:
            pass
        ctypes.windll.user32.MessageBoxW(None, details, "WorkerEXP — ошибка запуска", 0x10)
        raise SystemExit(1)
