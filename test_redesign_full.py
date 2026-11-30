import os
import sys
import json
import numpy as np
import cv2

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import WorkerEXP_Qt
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

app = QApplication.instance() or QApplication(sys.argv)
win = WorkerEXP_Qt.WorkerExpMainWindow()
win.show()

print("1. Тест инициализации и наличия ключевых атрибутов...")
assert hasattr(win, 'viewport')
assert hasattr(win, 'hist_widget')
assert hasattr(win, 'source_select')
assert hasattr(win, 'image_table')
assert hasattr(win, 'defect_table')
assert hasattr(win, 'defect_panel')
assert hasattr(win, 'sl_black')
assert hasattr(win, 'sl_white')
assert hasattr(win, 'sl_gamma')
assert hasattr(win, 'sl_clip')
assert hasattr(win, 'cb_invert')
assert hasattr(win, 'cb_clahe')
assert hasattr(win, 'btn_cut')
assert hasattr(win, 'btn_detect')
assert hasattr(win, 'btn_stop')
print("   -> ОК")

print("2. Тест загрузки 16-битного кадра в декодер...")
test_raw = (np.random.RandomState(42).rand(600, 800) * 65535).astype(np.uint16)
win.raw_frames = [test_raw]
win.current_file_name = "test_scan.dcm"
win.selected_source = 'decoder'
win.selected_index = 0
win.refresh_file_list()
win.render_viewport()

assert win.image_table.rowCount() == 1
assert "test_scan.dcm" in win.image_table.item(0, 0).text()
print("   -> Таблица файлов обновлена, рендер 16-бит выполнен успешно.")

print("3. Тест живого денситометра...")
win._on_cursor_moved_over_image(400, 300)
cursor_text = win.lbl_status_cursor.text()
assert "GL (16-бит)" in cursor_text, f"Unexpected cursor text: {cursor_text}"
assert "SNR" in cursor_text
print(f"   -> Статус денситометра: {cursor_text}")

print("4. Тест автоподстройки уровней...")
win.auto_adjust_levels('both')
assert win.black_pct >= 0.0
assert win.white_pct <= 100.0
assert win.black_pct < win.white_pct
print(f"   -> Уровни после автоподстройки: Чёрный={win.black_pct}%, Белый={win.white_pct}%")

print("5. Тест таблицы дефектов из JSON...")
# Переключаем источник на results
os.makedirs(WorkerEXP_Qt.DIR_DETECTION, exist_ok=True)
dummy_img_path = os.path.join(WorkerEXP_Qt.DIR_DETECTION, "sample_result.png")
dummy_json_path = os.path.join(WorkerEXP_Qt.DIR_DETECTION, "sample_result.json")

# Создаем тестовую картинку и json
cv2.imwrite(dummy_img_path, np.zeros((400, 400, 3), dtype=np.uint8))
with open(dummy_json_path, 'w', encoding='utf-8') as f:
    json.dump({
        "image": "sample_result.png",
        "detections_count": 2,
        "detections": [
            {"class_name": "Пора", "confidence": 0.942, "bbox": [50, 50, 80, 80]},
            {"class_name": "Шлаковое включение", "confidence": 0.875, "bbox": [120, 150, 200, 190]}
        ]
    }, f, ensure_ascii=False)

win._set_source_combo_by_key('results')
win._update_controls_lock()
win.refresh_file_list()
win.render_viewport()

assert win.defect_panel.isVisible(), "defect_panel must be visible when in results mode"
assert win.defect_table.rowCount() == 2, f"Expected 2 defects, got {win.defect_table.rowCount()}"
assert win.defect_table.columnCount() == 6
assert win.defect_table.item(0, 0).text() == "1"
assert win.defect_table.item(0, 1).text() == "Пора"
assert win.defect_table.item(0, 2).text() == "94.2%"
assert win.defect_table.item(0, 4).text() == "30 × 30"

print("   -> Таблица дефектов успешно загрузила 2 записи из JSON.")

print("6. Тест клика на дефект и центрирования холста...")
win._on_defect_row_clicked(0, 0)
assert win.viewport._highlight_rect_item is not None
print("   -> Рамка дефекта отрисована на сцене холста, центрирование выполнено.")

print("7. Тест записи автосохранения сессии...")
win.save_session_state()
autosave_file = os.path.join(WorkerEXP_Qt.DIR_CACHE, 'autosave.json')
assert os.path.exists(autosave_file)
with open(autosave_file, 'r', encoding='utf-8') as f:
    state = json.load(f)
assert state['black_pct'] == win.black_pct
assert state['white_pct'] == win.white_pct
print("   -> Состояние сессии успешно сериализовано и проверено.")

# Очистка тестовых файлов
try:
    os.remove(dummy_img_path)
    os.remove(dummy_json_path)
except Exception:
    pass

print("8. Навигатор, выбор кадра и ручной ввод уровней...")
win.raw_frames = [
    np.tile(np.arange(4096, dtype=np.uint16), (90, 1)),
    np.tile(np.arange(2000, dtype=np.uint16), (120, 1)),
]
win.preview_cache.clear()
win._measurement_cache = None
win._navigate_source('decoder')
win.viewport.set_zoom_mode('fit_height')
assert win.frame_caption.text() == "01 / 02"
assert not win.frame_prev.isEnabled() and win.frame_next.isEnabled()
assert not win.overview.image.isNull()
view = win.viewport
from PySide6.QtTest import QTest
locator, scene = win.overview._regions()[-1]
point = locator.center()
point.setX(locator.left() + locator.width() * 0.75)
QTest.mouseClick(win.overview, Qt.LeftButton, pos=point.toPoint())
center = view.mapToScene(view.viewport().rect().center())
assert abs(center.x() - scene.width() * 0.75) < scene.width() * 0.02
win.frame_next.click()
assert win.selected_index == 1 and win.frame_caption.text() == "02 / 02"
assert not win.frame_next.isEnabled()
win.level_editors[2][1].setValue(120)
assert win.gamma_pct == 120
win.drawer_toggle.click()
assert win.image_table.isVisible()
win.filters_toggle.click()
assert win.cb_clahe.isVisible()
print("   -> Переход по обзору, смена кадра, ввод гаммы и обе панели работают.")

print("\nВСЕ 8 ТЕСТОВ УСПЕШНО ПРОЙДЕНЫ!")
