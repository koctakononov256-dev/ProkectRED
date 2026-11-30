"""Session records for review, cutting and reproducible exports."""
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


REVIEW_STATUSES = ("Требует проверки", "Подтверждено", "Отклонено")
CUT_FILE = Path("_meta/cuts.json")
PANORAMA_FILE = Path("_meta/panoramas.json")
DETECTION_FILE = Path("_meta/run.json")
REVIEW_FILE = Path("_review/decisions.json")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_record(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Некорректная запись: {path}")
    return data


def write_record(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def file_identity(path):
    path = Path(path)
    with path.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest}


def source_key(path):
    normalized = os.path.normcase(os.path.realpath(path))
    return sha256(os.fsencode(normalized)).hexdigest()


def review_key(report):
    return file_identity(report)["sha256"]


def reviews_for(record, report):
    return record.get(review_key(report), {}).get("marks", {})


def validate_boundaries(width, cuts, minimum_width):
    positions = [0, *cuts, width]
    if any(b - a < minimum_width for a, b in zip(positions, positions[1:])):
        raise ValueError(f"Границы должны идти слева направо, ширина каждого тайла ≥ {minimum_width} пкс.")


def marker_warnings(markers, valid):
    warnings = []
    kept = {id(marker) for marker in valid}
    for marker in markers:
        x = round(marker["x_center"])
        if marker["value"] is None:
            warnings.append(f"Метка X={x}: номер не распознан.")
        elif id(marker) not in kept:
            warnings.append(f"Метка {marker['value']} (X={x}): исключена из расчёта.")
    for first, second in zip(valid, valid[1:]):
        gap = second["index"] - first["index"] - 1
        if gap > 0:
            warnings.append(f"Между X={round(first['x_center'])} и X={round(second['x_center'])}: пропущено меток — {gap}.")
    return warnings


def export_manifest(root, session_id, source_name, stale, cancelled):
    panorama = read_record(root / "05_defect_panoramas" / PANORAMA_FILE)
    cut = read_record(root / "06_defect_tiles" / CUT_FILE)
    detection = read_record(root / "09_detection_results" / DETECTION_FILE)
    files = {}
    for path in sorted(root.rglob("*")):
        if cancelled.is_set():
            raise InterruptedError("Экспорт отменён")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = file_identity(path)
    return {
        "schema": 1, "session": session_id, "created_utc": utc_now(),
        "current_source_name": source_name, "outdated": stale,
        "panoramas": panorama, "cutting": cut, "detection": detection,
        "files": files,
    }


def orient_point(x, y, orientation, inverse=False):
    """Map normalized edge coordinates between source and displayed geometry."""
    turns, horizontal, vertical = orientation
    if inverse:
        if horizontal:
            x = 1 - x
        if vertical:
            y = 1 - y
        turns = -turns
    for _ in range((turns // 90) % 4):
        x, y = 1 - y, x
    if not inverse:
        if horizontal:
            x = 1 - x
        if vertical:
            y = 1 - y
    return x, y
