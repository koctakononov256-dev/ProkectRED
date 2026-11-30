"""Exercise the packaged application with an isolated profile and a supplied DICOM."""
import json
from pathlib import Path
import time
from unittest.mock import patch

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox
from PIL import Image


def run(module, app, source, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    module.WorkerExpMainWindow._show_welcome_screen = lambda self: module.ensure_workspace_dirs()
    win = module.WorkerExpMainWindow()
    win.show()
    failures = []

    def message(parent, title, body, *args):
        if title not in ("Протокол готов", "Экспорт завершён"):
            failures.append(f"{title}: {body}")
        return QMessageBox.No

    for method in ("warning", "critical", "question", "information"):
        setattr(QMessageBox, method, staticmethod(message))

    def wait(until=None):
        deadline = time.monotonic() + 900
        while win.active_worker is not None or (until is not None and not until()):
            if time.monotonic() > deadline:
                raise TimeoutError(win.log_box.toPlainText())
            app.processEvents()
            if failures:
                raise RuntimeError("\n".join(failures))
            time.sleep(.025)
        app.processEvents()
        if failures:
            raise RuntimeError("\n".join(failures))

    module.ensure_workspace_dirs()
    assert win.load_local_file_from_path(str(Path(source).resolve()), notify=False)
    wait()
    if Path(source).name == "569-490.dcm":
        # This test file's measuring belt reads from the opposite orientation.
        win.cb_flip_h.setChecked(True)
        win.cb_flip_v.setChecked(True)
    win.auto_adjust_levels("both")
    assert win.save_to_workspace()
    wait()
    panoramas = module.image_paths(module.DIR_DEFECT_PANORAMAS)
    assert panoramas
    for panorama in panoramas:
        with Image.open(panorama) as image:
            assert image.mode == 'L'
    win.start_cutting()
    wait()
    metadata = module.read_record(Path(module.DIR_DEFECT_TILES) / module.CUT_FILE)
    name, draft = next((name, row) for name, row in metadata["panoramas"].items() if row.get("reference"))
    dialog = module.CutReviewDialog(metadata["panoramas"], name, Path(module.DIR_DEFECT_TILES) / "_meta",
                                    module.DigitBasedTiler.MIN_TILE_WIDTH, win, panorama_dir=module.DIR_DEFECT_PANORAMAS)
    dialog.show()
    app.processEvents()
    before = dialog._positions()
    dialog.add.click()
    assert dialog._positions() == before and dialog.preview.placing
    edges = [0, *before, draft["size"][0]]
    left, right = max(zip(edges, edges[1:]), key=lambda pair: pair[1] - pair[0])
    box = dialog.preview._image_rect()
    x = (left + right) // 2
    point = QPoint(round(box.left() + x * box.width() / draft["size"][0]), round(box.center().y()))
    expected = dialog.preview._x_at(point)
    event = QMouseEvent(QEvent.MouseButtonPress, QPointF(point), QPointF(dialog.preview.mapToGlobal(point)),
                        Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    app.sendEvent(dialog.preview, event)
    assert dialog._positions() == sorted([*before, expected]) and not dialog.preview.placing
    dialog.reject()
    pending = {name for name, row in metadata["panoramas"].items() if row["warnings"] and not row["reviews"]}
    confirmed = set()

    modal_exec = module.CutReviewDialog.exec

    def exec_review(dialog):
        def confirm_review():
            name = dialog.sources.currentText()
            try:
                dialog.reason.setText("Подтверждение на этапе автопроверки запуска")
                dialog._submit()
                if dialog.result() != QDialog.Accepted:
                    raise RuntimeError(f"Проверка не подтверждена: {name}")
                confirmed.add(name)
            except Exception as error:
                failures.append(str(error))
                dialog.reject()

        QTimer.singleShot(0, confirm_review)
        return modal_exec(dialog)

    with patch.object(module.CutReviewDialog, "exec", exec_review):
        win.btn_detect.trigger()
        wait(lambda: win.selected_source == 'results' and (Path(module.DIR_DETECTION) / module.DETECTION_FILE).is_file())
    assert confirmed == pending
    results = module.image_paths(module.DIR_DETECTION)
    assert results and len(results) == len(module.image_paths(module.DIR_DEFECT_TILES))
    win.start_protocol()
    wait()
    assert win._word_protocol_path().is_file()
    QFileDialog.getExistingDirectory = staticmethod(lambda *args: str(output))
    module.open_system_folder = lambda *_: None
    assert win.export_all_to_local_pc()
    wait()
    export = max(output.glob("WorkerEXP_Results_*"), key=lambda path: path.stat().st_mtime_ns)
    manifest = json.loads((export / "manifest.json").read_text(encoding="utf-8"))
    assert (export / "09_detection_results/protocol.docx").is_file()
    assert manifest["cutting"]["weights"]["sha256"] and manifest["detection"]["weights"]["sha256"]

    win._navigate_source('decoder')
    win.viewport.set_zoom_mode('1:1')
    win.viewport.centerOn(win.viewport.sceneRect().width() * .73, 300)
    before = win.viewport.mapToScene(win.viewport.viewport().rect().center())
    win.save_session_state()
    win.restore_session_state()
    wait()
    after = win.viewport.mapToScene(win.viewport.viewport().rect().center())
    assert win.viewport.transform().m11() == 1 and (before - after).manhattanLength() <= 4, (before, after)
    assert app.property("workerexpFontFamily") == "Golos Text"
    print(f"WORKEREXP_OFFLINE_OK panoramas={len(panoramas)} tiles={len(results)} export={export.name}", flush=True)
    return 0
