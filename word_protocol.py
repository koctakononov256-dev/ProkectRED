"""Populate the approved two-page protocol form without an Office dependency."""
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.dom import minidom
from zipfile import ZipFile

from report_generator import read_detections
from work_records import CUT_FILE, PANORAMA_FILE, REVIEW_FILE, read_record, reviews_for


def _children(node, tag):
    return [child for child in node.childNodes if child.nodeName == f"w:{tag}"]


def _text(node):
    return "".join(child.data for child in node.childNodes if child.nodeType == child.TEXT_NODE)


def _fill_cell(cell, text):
    paragraph, = _children(cell, "p")
    *empty, run = _children(paragraph, "r")
    for redundant in empty:
        paragraph.removeChild(redundant)
    for child in list(run.childNodes):
        if child.nodeName != "w:rPr":
            run.removeChild(child)
    doc = cell.ownerDocument
    for index, value in enumerate(text.split("\n")):
        if index:
            run.appendChild(doc.createElement("w:br"))
        element = doc.createElement("w:t")
        element.setAttribute("xml:space", "preserve")
        element.appendChild(doc.createTextNode(value))
        run.appendChild(element)


def _range_label(bounds):
    if isinstance(bounds, (list, tuple)) and len(bounds) == 2 and all(isinstance(n, int) for n in bounds):
        return "–".join(f"{n / 10:g}".replace(".", ",") for n in bounds)
    return ""


def _rows(results, tiles_dir, source_name, progress, cancelled, origin):
    panoramas = read_record(tiles_dir.parent / "05_defect_panoramas" / PANORAMA_FILE).get("files", {})
    cuts = read_record(tiles_dir / CUT_FILE).get("panoramas", {})
    positions = {}
    for number, (name, panorama) in enumerate(sorted(cuts.items()), 1):
        metadata = panoramas.get(name, {})
        source = metadata.get("source", {})
        for tile in panorama.get("tiles", []):
            positions[tile["file"]] = (metadata.get("frame", number), tile.get("range_mm"),
                                       source, metadata.get("source_key"))
    decisions = read_record(results / REVIEW_FILE)
    paths = sorted(results.glob("*.json"))
    if not paths:
        raise ValueError("Сначала выполните поиск дефектов. В сессии нет JSON-результатов.")

    records = []
    for index, path in enumerate(paths, 1):
        if cancelled.is_set():
            raise InterruptedError("Формирование протокола отменено.")
        report, marks = read_detections(path)
        filename = str(report.get("image") or path.name)
        frame, bounds, source, key = positions.get(filename, (None, None, {}, None))
        matches = origin == key if origin and key else (
            not source_name or not source.get("name") or source["name"] == source_name
        )
        if matches:
            records.append((path, filename, frame, bounds, source, key, marks))
        progress(index, len(paths), f"Протокол Word · {index}/{len(paths)}")

    origins = {key for _, _, _, _, _, key, _ in records if key}
    sources = {source.get("sha256") or source.get("name") for _, _, _, _, source, _, _ in records if source}
    if len(origins) > 1 or len(sources) > 1 or (sources and any(not source for _, _, _, _, source, _, _ in records)):
        raise ValueError("Нельзя однозначно отнести тайлы к одному исходному снимку. Проверьте данные сессии.")
    if not records:
        raise ValueError("Для выбранного исходного снимка нет результатов детекции.")
    rows = []
    for path, filename, frame, bounds, _, _, marks in records:
        label = f"{int(frame):02d}" if frame is not None else Path(filename).stem
        span = _range_label(bounds)
        if span:
            label += f" / {span}"
        elif frame is not None:
            tile_id = Path(filename).stem.rsplit("_tile_", 1)[-1]
            label += f" / {tile_id}"
        descriptions = []
        reviewed = reviews_for(decisions, path)
        for index, mark in enumerate(marks):
            decision = reviewed.get(str(index), {})
            status = decision.get("status", mark["status"])
            comment = decision.get("comment", "")
            description = f'{mark["class_name"]} ({status.lower()})'
            if comment:
                description += f". {comment}"
            descriptions.append(description)
        rows.append((label, "\n".join(descriptions) or "Отметок модели нет"))
    return rows


def generate_word_protocol(results_dir, tiles_dir, source_name, output_dir, progress, cancelled, *, origin=None):
    rows = _rows(Path(results_dir), Path(tiles_dir), source_name, progress, cancelled, origin)
    template = Path(__file__).with_name("protocol_template.docx")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prefix = f"{origin}_" if origin else ""
    filename = output / f'protocol_{prefix}{datetime.now():%Y%m%d_%H%M%S_%f}.docx'
    staged = None
    try:
        with ZipFile(template) as original:
            document = minidom.parseString(original.read("word/document.xml"))
            table, = (
                table for table in document.getElementsByTagName("w:tbl")
                if any(
                    item.getAttribute("w:val") == "WorkerEXP.RK"
                    for props in _children(table, "tblPr") for item in _children(props, "tblCaption")
                )
            )
            old_rows = _children(table, "tr")[2:]
            for row in old_rows:
                table.removeChild(row)
            for index, (label, description) in enumerate(rows):
                if cancelled.is_set():
                    raise InterruptedError("Формирование протокола отменено.")
                row = old_rows[min(index, 1)].cloneNode(deep=True)
                cells = _children(row, "tc")
                _fill_cell(cells[4], label)
                _fill_cell(cells[6], description)
                table.appendChild(row)
            for text in document.getElementsByTagName("w:t"):
                value = _text(text)
                if value.startswith("{{ИСХОДНИК}}"):
                    for child in list(text.childNodes):
                        text.removeChild(child)
                    source = f"Исходник {source_name}" if source_name else "Исходный файл не указан"
                    text.appendChild(document.createTextNode(value.replace("{{ИСХОДНИК}}", source, 1)))
            with NamedTemporaryFile(dir=output, suffix=".tmp", delete=False) as handle:
                staged = Path(handle.name)
                with ZipFile(handle, mode="w") as filled:
                    for member in original.infolist():
                        content = document.toxml(encoding="utf-8") if member.filename == "word/document.xml" else original.read(member)
                        filled.writestr(member, content)
        if cancelled.is_set():
            raise InterruptedError("Формирование протокола отменено.")
        staged.replace(filename)
        return filename
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
