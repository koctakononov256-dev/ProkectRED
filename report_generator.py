"""Read legacy and current detection files and build an offline HTML protocol."""

import base64
from collections import Counter
from datetime import datetime
from html import escape
from io import BytesIO
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from work_records import REVIEW_FILE, REVIEW_STATUSES, read_record, reviews_for


def read_detections(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("detections"), list):
        raise ValueError("Отсутствует список детекций")
    detections = []
    for item in data["detections"]:
        if not isinstance(item, dict):
            raise ValueError("Некорректная запись о дефекте")
        bbox = item.get("bbox") or item.get("bbox_tile")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError("Некорректные координаты дефекта")
        box = [int(number) for number in bbox]
        confidence = float(item.get("confidence", 0.0))
        if box[0] >= box[2] or box[1] >= box[3] or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Некорректные размеры или уверенность")
        detections.append(dict(item, bbox=box, confidence=confidence,
                               class_name=str(item.get("class_name") or "Дефект"),
                               status=str(item.get("status") or "Требует проверки")))
    return data, detections


def _thumbnail(image, bbox):
    x1, y1, x2, y2 = bbox
    if x2 <= 0 or y2 <= 0 or x1 >= image.width or y1 >= image.height:
        return "За границами изображения"
    padding = max(12, min(90, round(max(x2 - x1, y2 - y1) * 0.35)))
    left, top = max(0, x1 - padding), max(0, y1 - padding)
    right, bottom = min(image.width, x2 + padding), min(image.height, y2 + padding)
    cropped = image.crop((left, top, right, bottom)).convert("RGB")
    scale = min(1, 240 / cropped.width, 150 / cropped.height)
    cropped.thumbnail((240, 150), Image.Resampling.LANCZOS)
    ImageDraw.Draw(cropped).rectangle(
        tuple(round(coord * scale) for coord in (x1 - left, y1 - top, x2 - left, y2 - top)),
        outline="#F58B72", width=1,
    )
    buffer = BytesIO()
    cropped.save(buffer, "JPEG", quality=86)
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img alt="Область дефекта" src="data:image/jpeg;base64,{payload}">'


def generate_protocol(results_dir, tiles_dir, session_id, source_name, progress, cancelled):
    results = Path(results_dir)
    tile_path = Path(tiles_dir)
    reports = sorted(results.glob("*.json"))
    if not reports:
        raise ValueError("Сначала выполните поиск дефектов. В сессии нет JSON-результатов.")
    classes = Counter()
    review_totals = Counter({status: 0 for status in REVIEW_STATUSES})
    reviews = read_record(results / REVIEW_FILE)
    bands = Counter()
    rows = []
    issues = []
    analyzed = 0
    for index, report in enumerate(reports, 1):
        if cancelled.is_set():
            raise InterruptedError("Формирование протокола отменено")
        try:
            data, detections = read_detections(report)
            filename = str(data.get("image") or report.stem)
            if Path(filename).name != filename:
                raise ValueError("Некорректное имя изображения")
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            issues.append(f"{report.name} — {exc}")
            continue

        analyzed += 1
        image = None
        if detections:
            for path in (tile_path / filename, results / filename):
                try:
                    image = Image.open(path)
                    break
                except (OSError, ValueError, Image.DecompressionBombError):
                    continue
            if image is None:
                issues.append(f"{filename} — изображение недоступно")
        try:
            decisions = reviews_for(reviews, report) if detections and reviews else {}
            for row, detection in enumerate(detections):
                decision = decisions.get(str(row), {})
                status = decision.get("status", detection["status"])
                comment = decision.get("comment", "")
                review_totals[status] += 1
                box = detection["bbox"]
                name = detection["class_name"]
                score = detection["confidence"] * 100
                classes[name] += 1
                bands["≥ 75%"] += score >= 75
                bands["50–<75%"] += 50 <= score < 75
                bands["< 50%"] += score < 50
                thumb = "Нет изображения"
                if image is not None:
                    try:
                        thumb = _thumbnail(image, box)
                    except (OSError, ValueError, Image.DecompressionBombError) as exc:
                        issues.append(f"{filename} — {exc}")
                x1, y1, x2, y2 = box
                rows.append(
                    f"<tr><td>{len(rows) + 1}</td><td>{escape(filename)}</td>"
                    f"<td>{escape(name)}</td><td>{score:.1f}%</td>"
                    f"<td>{x1}, {y1}<br>{x2-x1} × {y2-y1}</td>"
                    f"<td>{escape(status)}</td><td>{escape(comment)}</td><td>{thumb}</td></tr>"
                )
        finally:
            if image is not None:
                image.close()
        progress(index, len(reports), f"Протокол · {index}/{len(reports)}")

    if not analyzed:
        raise ValueError("Не удалось прочитать результаты. " + "; ".join(issues[:4]))
    if cancelled.is_set():
        raise InterruptedError("Формирование протокола отменено")

    def distribution(counts):
        return "".join(f"<li>{escape(label)} <strong>{n}</strong></li>" for label, n in counts.items()) or "<li>Нет отметок</li>"

    details = ""
    if issues:
        details = "<h2>Замечания к данным</h2><ul>" + "".join(f"<li>{escape(issue)}</li>" for issue in issues) + "</ul>"
    body = "".join(rows) or '<tr><td colspan="8">Модель не сформировала отметок.</td></tr>'
    html = f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WorkerEXP · Протокол контроля</title>
<style>
* {{box-sizing:border-box}} body {{margin:0;background:#f4f6f9;color:#172536;font:15px/1.5 system-ui,sans-serif}}
main {{max-width:1160px;margin:36px auto;padding:32px;background:white}} header {{border-top:5px solid #0079c2;padding:20px 0}}
h1 {{font-size:30px;margin:.15em 0}} h2 {{font-size:19px}} p {{margin:.45em 0}}
small {{color:#475c73}} .summary {{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
section {{background:#f4f6f9;padding:14px}} .metric {{display:block;color:#005baa;font-size:29px}}
ul {{margin:.45em 0;padding-left:20px}} td,th {{padding:9px;border-bottom:1px solid #d6dfe9;text-align:left;overflow-wrap:anywhere}}
table {{width:100%;border-collapse:collapse}} th {{color:#005baa;background:#f4f6f9}}
img {{display:block;max-width:100%;height:auto;background:#172536}}
@media(max-width:720px) {{main {{padding:16px;margin:0}} .summary {{grid-template-columns:1fr 1fr}}}}
@media print {{body,main {{margin:0;padding:0;background:white}} thead {{display:table-header-group}} tr,section {{break-inside:avoid}}}}
</style></head><body><main><header><small>WorkerEXP · Цифровая радиография</small>
<h1>Протокол контроля</h1><p>Сессия {escape(session_id)} · {datetime.now().astimezone():%d.%m.%Y %H:%M %z}</p>
<p>Исходный файл: {escape(source_name or "Не указан")}</p></header>
<div class="summary"><section>Проанализировано тайлов<strong class="metric">{analyzed}</strong></section>
<section>Отметок модели<strong class="metric">{len(rows)}</strong></section>
<section>Классы<ul>{distribution(classes)}</ul></section>
<section>Уверенность<ul>{distribution(bands)}</ul></section></div>
<h2>Решения оператора</h2><ul>{distribution(review_totals)}</ul>
<h2>Таблица дефектов</h2>
<table><thead><tr><th>№</th><th>Тайл</th><th>Класс</th><th>Уверенность</th><th>X, Y / Ш × В, пкс</th><th>Статус</th><th>Комментарий</th><th>Область</th></tr></thead>
<tbody>{body}</tbody></table>{details}</main></body></html>"""
    target = results / "protocol.html"
    temporary = target.with_suffix(".html.tmp")
    try:
        temporary.write_text(html, encoding="utf-8")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target, len(issues)
