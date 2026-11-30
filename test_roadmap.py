"""Regression checks for session navigation, cut edits, review and export."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
from threading import Event
from unittest.mock import Mock, patch
from zipfile import ZipFile

test_profile = TemporaryDirectory(prefix="wexp-roadmap-")
os.environ["HOME"] = test_profile.name
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
import numpy as np
from PIL import Image

import WorkerEXP_Qt as m
from cut_review import CutReviewDialog
from word_protocol import generate_word_protocol
from work_records import CUT_FILE, REVIEW_FILE, file_identity, marker_warnings, orient_point, read_record, write_record


def check_model_inputs(root):
    tiler = m.DigitBasedTiler(output_dir=root / "digit_windows")
    panorama = np.zeros((970, 1030, 3), dtype=np.uint8)
    panorama[510:540, 520:540, 0] = 1
    panorama[925:955, 990:1010, 1] = 1

    def find_boxes(window, *, imgsz, rect, **_):
        assert window.shape == (640, 640, 3) and imgsz == 640 and rect is False
        boxes = []
        for channel in range(2):
            ys, xs = np.nonzero(window[:, :, channel])
            if len(xs):
                boxes.append(SimpleNamespace(
                    xyxy=m.torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]]),
                    conf=m.torch.tensor([0.9]),
                ))
        return [SimpleNamespace(boxes=boxes)]

    tiler.model = Mock(side_effect=find_boxes)
    markers = tiler.detect_markers(panorama)
    assert tiler.model.call_count == 4
    assert {item["bbox"] for item in markers} == {(520, 510, 540, 540), (990, 925, 1010, 955)}
    assert len(markers) == 2

    models = root / "defect_model"
    models.mkdir()
    weights = models / "best.pt"
    weights.touch()
    config = models / "config.json"
    model = Mock(return_value=[], overrides={"imgsz": 800})
    detector = m.YOLODetector(model_path=str(weights))
    with patch.object(m, "DIR_DEFECT_MODEL", str(models)), patch.object(m, "get_yolo", return_value=model):
        assert detector.setup()
        detector._predict(panorama)
        assert model.call_args.kwargs["imgsz"] == 800 and model.call_args.kwargs["rect"] is True

        config.write_text('{"imgsize": [640, 960]}', encoding="utf-8")
        assert detector.setup()
        model.reset_mock()
        detector.use_half = True
        model.side_effect = [RuntimeError("FP16 unavailable"), []]
        detector._predict([panorama, panorama])
        assert [call.kwargs["half"] for call in model.call_args_list] == [True, False]
        assert all(call.kwargs["imgsz"] == (640, 960) and call.kwargs["rect"] is False
                   for call in model.call_args_list)

        config.write_text('{"imgsz": true}', encoding="utf-8")
        try:
            detector.setup()
        except ValueError as exc:
            assert "config.json" in str(exc)
        else:
            raise AssertionError("Некорректный imgsz должен остановить запуск")

    print("OK: окна 640 × 640, координаты меток и размер входа модели дефектов")


def check_weight_import(root):
    target = root / "best.pt"
    previous = root / "best.previous.pt"
    incoming = root / "yolo11s.pt"
    target.write_bytes(b"old")
    incoming.write_bytes(b"new")
    cancel = Event()
    valid_model = Mock()
    valid_model.predict.return_value = [SimpleNamespace(boxes=[])]

    with patch.object(m, "YOLO", return_value=valid_model) as load:
        assert m.install_yolo_weights(incoming, target, cancel) == target
        assert (target.read_bytes(), previous.read_bytes()) == (b"new", b"old")
        assert Path(load.call_args.args[0]).parent.parent == root
        assert m.install_yolo_weights(previous, target, cancel) == target
        assert (target.read_bytes(), previous.read_bytes()) == (b"old", b"new")

        valid_model.predict.return_value = [SimpleNamespace(boxes=None)]
        try:
            m.install_yolo_weights(incoming, target, cancel)
        except ValueError:
            pass
        else:
            raise AssertionError("Модель без рамок не должна заменять рабочие веса")
        assert (target.read_bytes(), previous.read_bytes()) == (b"old", b"new")

        cancel.set()
        try:
            m.install_yolo_weights(incoming, target, cancel)
        except InterruptedError:
            pass
        else:
            raise AssertionError("Отмена должна остановить импорт весов")
        assert (target.read_bytes(), previous.read_bytes()) == (b"old", b"new")

    print("OK: проверка новых весов, защита текущей модели и откат")


def run():
    app = QApplication([])
    m.WorkerExpMainWindow._show_welcome_screen = lambda self: m.ensure_workspace_dirs()
    win = m.WorkerExpMainWindow()
    messages = []
    for message in ("warning", "critical", "question", "information"):
        setattr(QMessageBox, message, staticmethod(lambda _, title, body, *args: messages.append((title, body))))
    m.open_system_folder = lambda *_: None
    m.ensure_workspace_dirs()
    check_model_inputs(Path(test_profile.name))
    check_weight_import(Path(test_profile.name))
    win.show()
    app.processEvents()

    def wait():
        deadline = time.monotonic() + 30
        while win.active_worker is not None:
            assert time.monotonic() < deadline
            app.processEvents()
            time.sleep(.005)
        app.processEvents()

    source = Path(test_profile.name) / ("очень-длинное-имя-цифрового-снимка-" * 3 + ".tif")
    frame = np.tile(np.arange(5400, dtype=np.uint16), (160, 1))
    Image.fromarray(frame).save(source, save_all=True, append_images=[Image.fromarray(frame[:, :4200])])
    assert win.load_local_file_from_path(str(source))
    wait()
    assert len(win.raw_frames) == 2, messages
    assert win.save_to_workspace()
    wait()
    choices = m.image_paths(m.DIR_DEFECT_PANORAMAS)
    assert len(choices) == 2 and read_record(Path(m.DIR_DEFECT_PANORAMAS) / m.PANORAMA_FILE)["files"][choices[0].name]["source"] == file_identity(source)

    win.viewport.set_zoom_mode("1:1")
    region, scene = win.overview._regions()[-1]
    QTest.mouseClick(win.overview, Qt.LeftButton, pos=QPoint(round(region.left() + .76 * region.width()), round(region.center().y())))
    point = win.viewport.mapToScene(win.viewport.viewport().rect().center())
    win._step_frame(1)
    win.viewport.set_zoom_mode("fit_both")
    win._step_frame(-1)
    close = lambda x, y: (x - y).manhattanLength() <= 4
    assert close(point, win.viewport.mapToScene(win.viewport.viewport().rect().center()))
    win._navigate_source("panoramas")
    win._step_frame(1)
    win._navigate_source("decoder")
    assert win.viewport.transform().m11() == 1
    assert close(point, win.viewport.mapToScene(win.viewport.viewport().rect().center()))
    win.save_session_state()
    win.restore_session_state()
    wait()
    assert close(point, win.viewport.mapToScene(win.viewport.viewport().rect().center()))
    win._navigate_source("panoramas")
    assert win.selected_index == 1
    for rotation in (0, 90, 180, 270):
        for flips in ((False,False),(True,False),(False,True),(True,True)):
            assert all(abs(a-b)<1e-9 for a,b in zip((.76,.4), orient_point(*orient_point(.76,.4,(rotation,*flips)), (rotation,*flips), inverse=True)))
    print("OK: сохранённые кадры, позиция и преобразования геометрии")

    first, second = {"index": 0, "x_center": 30, "value": 12}, {"index": 2, "x_center": 310, "value": 14}
    assert "пропущено" in marker_warnings([first,second],[first,second])[-1]
    pano = choices[0]
    width, height = 5400, 160
    cuts = [1100, 3000]
    metadata = {"panoramas": {pano.name: {"panorama": file_identity(pano), "size": [width,height],
                "base": pano.stem, "cuts_px": [], "ranges_mm": [], "markers": [], "tiles": [],
                "warnings": ["Нет метки 13"], "reviews": []}}}
    tile_folder = Path(m.DIR_DEFECT_TILES)
    reference = tile_folder / "_meta/reference.png"
    reference.parent.mkdir(exist_ok=True)
    with Image.open(pano) as im:
        im.resize((1080,32)).save(reference)
    metadata["panoramas"][pano.name]["reference"] = reference.name
    write_record(tile_folder / CUT_FILE, metadata)
    dialog = CutReviewDialog(metadata["panoramas"], pano.name, tile_folder / "_meta", 20, win,
                             panorama_dir=pano.parent)
    assert "Нет метки 13" in dialog.warnings.toPlainText()
    dialog.show()
    app.processEvents()
    for _ in range(20):
        dialog.add.click()
    assert dialog.bounds.count() == 0 and not dialog.preview.placing
    dialog.add.click()
    assert dialog.preview.placing and dialog.bounds.count() == 0
    dialog.preview.change_zoom(4, 1200)
    deadline = time.monotonic() + 5
    while dialog.preview.detail.isNull() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.01)
    assert dialog.preview.detail.width() == width
    area = dialog.preview._image_rect()
    fraction = (1200 - dialog.preview.scroll.value()) * dialog.preview.zoom / width
    point = QPoint(round(area.left() + area.width() * fraction), round(area.center().y()))
    expected = dialog.preview._x_at(point)
    assert abs(expected - 1200) < 5
    QTest.mouseClick(dialog.preview, Qt.LeftButton, pos=point)
    assert dialog._positions() == [expected] and not dialog.preview.placing
    dialog.add.click()
    QTest.mouseClick(dialog.preview, Qt.LeftButton, pos=point)
    assert dialog._positions() == [expected] and dialog.preview.placing
    assert "слишком близко" in dialog.note.text()
    QTest.keyClick(dialog, Qt.Key_Escape)
    assert not dialog.preview.placing and dialog.isVisible()
    dialog.preview.reset_zoom()
    area = dialog.preview._image_rect()
    placed = [expected]
    for fraction in (.72, .13, .85, .57, .92):
        dialog.add.click()
        point = QPoint(round(area.left() + area.width() * fraction), round(area.center().y()))
        placed.append(dialog.preview._x_at(point))
        QTest.mouseClick(dialog.preview, Qt.LeftButton, pos=point)
    assert dialog._positions() == sorted(placed) and len(set(placed)) == 6
    dialog.close()
    assert win._apply_cut_review(pano.name, cuts, "Сверено с контрольными координатами")
    wait()
    current = read_record(tile_folder / CUT_FILE)["panoramas"][pano.name]
    assert current["reviews"][-1]["after_px"] == cuts and len(current["tiles"]) == 3
    assert [v["rect_px"] for v in current["tiles"]] == [[0,0,1100,160],[1100,0,3000,160],[3000,0,5400,160]]
    for expected in current["tiles"]:
        with Image.open(tile_folder / expected["file"]) as im:
            assert im.width == expected["rect_px"][2] - expected["rect_px"][0] and im.mode == "L"

    launches = []
    real_detector = m.DetectorWorker
    m.DetectorWorker = lambda _model, _tiles, _results, cancel: m.JobWorker(
        lambda *_: launches.append(True) or 0, cancel)
    cut_path = tile_folder / CUT_FILE
    records = read_record(cut_path)
    pending = [path.name for path in choices]
    records["panoramas"][pano.name]["reviews"] = []
    records["panoramas"][pending[1]] = {"cuts_px": [], "warnings": ["Нет метки"], "reviews": []}
    write_record(cut_path, records)

    QTimer.singleShot(0, lambda: app.activeModalWidget().reject())
    win.btn_detect.trigger()
    assert win.active_worker is None and not launches
    assert "отменён" in win.status_bar.currentMessage()

    confirmed = []

    def accept_next():
        dialog = app.activeModalWidget()
        if isinstance(dialog, CutReviewDialog):
            name = dialog.sources.currentText()
            assert name == pending[len(confirmed)] and not launches
            assert dialog.sources.count() == len(pending) - len(confirmed)
            confirmed.append(name)
            dialog.reason.setText("Контроль автоматического продолжения")
            dialog._submit()
        if len(confirmed) < len(pending):
            QTimer.singleShot(20, accept_next)

    QTimer.singleShot(0, accept_next)
    win.btn_detect.trigger()
    deadline = time.monotonic() + 15
    while not launches or win.active_worker is not None:
        assert time.monotonic() < deadline, (confirmed, messages)
        app.processEvents()
        time.sleep(.01)
    assert confirmed == pending and launches == [True]
    m.DetectorWorker = real_detector
    print("OK: отмена проверки и один автозапуск после двух подтверждений")

    results = Path(m.DIR_DETECTION)
    for i, path in enumerate(sorted(tile_folder.glob("*.jpg"))):
        Image.new("RGB", (100,100)).save(results / path.name)
        write_record((results / path.name).with_suffix(".json"), {"image": path.name, "detections":
            [{"bbox": [15,15,25,30], "class_name": "Синтетическая отметка", "confidence": .7}] if i != 1 else []})
    write_record(results / m.DETECTION_FILE, {"cut_revision": read_record(tile_folder / CUT_FILE)["revision"]})
    win._navigate_source("results")
    assert win.defect_table.rowCount() == 1
    report = Path(win._get_selected_file_path()).with_suffix(".json")
    original = report.read_bytes()
    win._save_mark_review(0, "Подтверждено", "Синтетический контроль <угол>")
    assert report.read_bytes() == original
    win.save_session_state()
    win.restore_session_state()
    wait()
    assert win.defect_table.item(0,5).text() == "Подтверждено"
    assert win.defect_table.item(0,5).toolTip() == "Синтетический контроль <угол>"
    win.defect_table.selectRow(0)
    win._next_mark()
    assert win.selected_index == 2 and win.defect_table.currentRow() == 0
    win.start_protocol()
    wait()
    with ZipFile(win._word_protocol_path()) as word:
        content = word.read("word/document.xml").decode("utf-8")
        assert "Синтетический контроль &lt;угол&gt;" in content and "подтверждено" in content
    html = win._protocol_path().read_text(encoding="utf-8")
    assert "Синтетический контроль &lt;угол&gt;" in html and "Подтверждено" in html
    output = Path(test_profile.name)
    QFileDialog.getExistingDirectory = staticmethod(lambda *args: str(output))
    assert win.export_all_to_local_pc()
    wait()
    export = next(output.glob("WorkerEXP_Results_*"))
    manifest = read_record(export / "manifest.json")
    assert (export / "09_detection_results" / REVIEW_FILE).is_file()
    assert (export / "09_detection_results/protocol.docx").read_bytes() == win._word_protocol_path().read_bytes()
    assert manifest["panoramas"]["files"] and manifest["cutting"]["panoramas"][pano.name]["tiles"]
    assert manifest["files"]["09_detection_results/protocol.html"] == file_identity(export / "09_detection_results/protocol.html")
    win._navigate_source("preview")
    assert win._apply_cut_review(pano.name, [1000,3000], "Уточнена первая граница")
    wait()
    assert win._detection_outdated and not win.action_protocol.isEnabled()
    print("OK: редактор границ, аудит, решения, протокол и манифест")

    win._navigate_source("decoder")
    win.sl_gamma.setValue(105)
    win._request_preview()
    win.sl_gamma.setValue(145)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        app.processEvents()
        if win._preview_future is None and not win._render_debounce_timer.isActive():
            break
        time.sleep(.01)
    assert win._preview_future is None and "Гамма: 145%" in win.viewport_meta.text()

    first_dir = output / "Серия 1"
    second_dir = output / "Серия 2"
    first_dir.mkdir()
    second_dir.mkdir()
    first = first_dir / "серия.tif"
    second = second_dir / first.name
    Image.fromarray(frame).save(first, save_all=True, append_images=[Image.fromarray(frame[:, :4200])])
    Image.fromarray(frame + 90).save(second)
    (second_dir / "000-битый.dcm").write_bytes(b"not a radiograph")
    (second_dir / "заметки.txt").write_text("служебный файл", encoding="utf-8")
    (second_dir / "вложенная").mkdir()
    (second_dir / "вложенная/другой.tif").write_bytes(b"ignored")

    assert [action.text() for action in win.menuBar().actions()][:2] == ["Файл", "Рабочие папки"]
    QFileDialog.getOpenFileNames = staticmethod(lambda *_: ([str(first), str(first)], ""))
    win.action_open.trigger()
    wait()
    assert win.current_file_path == str(first) and list(win._input_files).count(str(first)) == 1
    win._step_frame(1)
    win.sl_gamma.setValue(145)
    assert win.save_current_frame()
    wait()
    panoramas = Path(m.DIR_DEFECT_PANORAMAS)
    first_saved = panoramas / "серия_002.png"
    assert first_saved.is_file() and not (panoramas / "серия_001.png").exists()
    before = file_identity(first_saved)

    win._step_frame(-1)
    assert win.gamma_pct == 100
    win.sl_gamma.setValue(125)
    input_to_cut = []
    original_tiler = m.TilerWorker
    try:
        m.TilerWorker = lambda model, folder, target, cancel: m.JobWorker(
            lambda *_: input_to_cut.extend(path.name for path in m.image_paths(folder)) or 1, cancel
        )
        win.start_cutting()
        wait()
    finally:
        m.TilerWorker = original_tiler
    assert "серия_002.png" in input_to_cut and "серия_001.png" not in input_to_cut
    win._navigate_source("decoder")
    win._step_frame(1)
    assert win.gamma_pct == 145 and not win.panoramas_dirty
    win._step_frame(-1)
    assert win.gamma_pct == 125 and win.panoramas_dirty

    QFileDialog.getExistingDirectory = staticmethod(lambda *_: str(second_dir))
    win.action_folder.trigger()
    wait()
    assert win.current_file_path == str(second) and win.gamma_pct == 100
    assert str(second_dir / "000-битый.dcm") in win._input_files
    assert not any("заметки.txt" in path or "вложенная" in path for path in win._input_files)
    assert win.save_current_frame()
    wait()
    other = panoramas / "серия_2_001.png"
    assert other.is_file() and file_identity(first_saved) == before

    win.input_select.setCurrentIndex(win.input_select.findData(str(first)))
    wait()
    assert win.current_file_path == str(first) and win.gamma_pct == 125
    assert win.save_current_frame()
    wait()
    records = read_record(panoramas / m.PANORAMA_FILE)["files"]
    assert records[first_saved.name]["source_key"] != records[other.name]["source_key"]
    assert records["серия_001.png"]["correction"]["gamma_pct"] == 125
    assert file_identity(first_saved) == before
    win.save_session_state()
    win.restore_session_state()
    wait()
    assert win.gamma_pct == 125 and win.input_select.findData(str(second)) != -1

    extra_png = output / "добавочный.png"
    extra_tif = output / "добавочный.tif"
    Image.fromarray(frame[:, :120]).save(extra_png)
    Image.fromarray(frame[:, :240]).save(extra_tif)
    previous_inputs = list(win._input_files)
    QFileDialog.getOpenFileNames = staticmethod(
        lambda *_: ([str(first), str(extra_png), str(extra_tif), str(extra_png)], "")
    )
    win.btn_add_inputs.click()
    wait()
    assert list(win._input_files) == [*previous_inputs, str(extra_png), str(extra_tif)]
    assert win.current_file_path == str(extra_png) and win.raw_frames[0].shape[1] == 120
    win.input_select.setCurrentIndex(win.input_select.findData(str(extra_tif)))
    wait()
    assert win.current_file_path == str(extra_tif) and win.raw_frames[0].shape[1] == 240
    win.restore_session_state()
    wait()
    assert win.current_file_path == str(extra_tif) and win.input_select.findData(str(extra_png)) != -1
    win.input_select.setCurrentIndex(win.input_select.findData(str(first)))
    wait()
    assert win.current_file_path == str(first) and win.gamma_pct == 125
    print("OK: добавление нескольких снимков к сессии, переключение и восстановление списка")

    report_root = output / "Отчёты по разным исходникам"
    report_tiles = report_root / "06_defect_tiles"
    report_results = report_root / "09_detection_results"
    subset = {image.name: records[image.name] for image in (first_saved, other)}
    write_record(report_root / "05_defect_panoramas" / m.PANORAMA_FILE, {"files": subset})
    cut_sources = {}
    for index, name in enumerate(subset, 1):
        tile = f"source{index}_tile_000.jpg"
        cut_sources[name] = {"tiles": [{"file": tile, "range_mm": [0, 300]}]}
        write_record((report_results / tile).with_suffix(".json"), {
            "image": tile,
            "detections": [{"bbox": [1, 1, 5, 5], "class_name": f"Отметка исходника {index}", "confidence": .9}],
        })
    write_record(report_tiles / CUT_FILE, {"panoramas": cut_sources})
    first_report = generate_word_protocol(
        report_results, report_tiles, first.name, report_root, lambda *_: None, Event(),
        origin=subset[first_saved.name]["source_key"],
    )
    with ZipFile(first_report) as archive:
        xml = archive.read("word/document.xml").decode()
        assert "Отметка исходника 1" in xml and "Отметка исходника 2" not in xml
    print("OK: открытие папки, исходники с одинаковым именем, сохранение одного кадра и разделение отчётов")
    win._shutdown_preview()
    assert all(title in ("Протокол готов", "Экспорт завершён") for title, _ in messages), messages
    print("OK: при быстрых изменениях отображается последняя гамма")


if __name__ == "__main__":
    run()
