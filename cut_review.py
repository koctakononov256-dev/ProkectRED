"""Operator review of automatically proposed cut boundaries."""
from pathlib import Path

from PySide6.QtCore import QObject, QRectF, Qt, Signal, Slot, QThreadPool
from PySide6.QtGui import QColor, QImage, QImageReader, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget,
    QMessageBox, QPlainTextEdit, QPushButton, QScrollBar, QVBoxLayout, QWidget,
)

from ui_theme import ThemeComboBox
from work_records import validate_boundaries


class _ImageLoad(QObject):
    loaded = Signal(int, QImage)

    def __init__(self, generation, path):
        super().__init__()
        self.generation = generation
        self.path = str(path)

    def run(self):
        self.loaded.emit(self.generation, QImageReader(self.path).read())


class CutPreview(QWidget):
    boundary_clicked = Signal(int)
    cursor_x_changed = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(152)
        self.setMouseTracking(True)
        self.setAccessibleName("Панорама для установки границы")
        self.scroll = QScrollBar(Qt.Horizontal)
        self.scroll.valueChanged.connect(lambda _: self.update())
        self.image = QImage()
        self.detail = QImage()
        self.width_px = 0
        self.cuts = []
        self.selected = -1
        self.placing = False
        self.hover_x = None
        self.zoom = 1.
        self._generation = 0
        self._detail_requested = False
        self._source_path = None

    def set_source(self, reference, source, width):
        self._generation += 1
        self._detail_requested = False
        self._source_path = source
        self.image = QImage(str(reference)) if reference else QImage()
        self.detail = QImage()
        self.width_px = width
        self.set_placing(False)
        self.reset_zoom()
        if self.image.isNull():
            self._request_detail()

    def set_placing(self, enabled):
        self.placing = enabled
        self.hover_x = None
        self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)
        self.update()

    def reset_zoom(self):
        self.zoom = 1.
        self._update_scroll(0)

    def _update_scroll(self, left):
        span = self.width_px / self.zoom
        self.scroll.setRange(0, max(0, round(self.width_px - span)))
        self.scroll.setPageStep(max(1, round(span)))
        self.scroll.setSingleStep(max(1, round(span / max(1, self.width()))))
        self.scroll.setValue(round(left))
        self.hover_x = None
        self.update()

    def change_zoom(self, factor, x=None):
        if self.width_px < 2 or self.image.isNull():
            return
        old_span = self.width_px / self.zoom
        left = self.scroll.value()
        fraction = .5 if x is None else (x - left) / old_span
        self.zoom = min(64., max(1., self.zoom * factor))
        self._update_scroll(left + fraction * (old_span - self.width_px / self.zoom))
        if self.zoom > 1:
            self._request_detail()

    def _request_detail(self):
        if self._detail_requested or not self._source_path or not self.width_px:
            return
        self._detail_requested = True
        reader = _ImageLoad(self._generation, self._source_path)
        reader.loaded.connect(self._set_detail, Qt.QueuedConnection)
        QThreadPool.globalInstance().start(reader.run)

    @Slot(int, QImage)
    def _set_detail(self, generation, image):
        if generation == self._generation and not image.isNull():
            self.detail = image
            if self.image.isNull():
                self.image = image
            self.update()

    def _image_rect(self):
        if self.image.isNull() or not self.width_px:
            return QRectF()
        bounds = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        width = self.image.width() / self.zoom
        scale = min(bounds.width() / width, bounds.height() / self.image.height())
        result = QRectF(0, 0, width * scale, self.image.height() * scale)
        result.moveCenter(bounds.center())
        return result

    def _x_at(self, point):
        box = self._image_rect()
        if box.isEmpty() or not box.contains(point):
            return None
        span = self.width_px / self.zoom
        return round(self.scroll.value() + (point.x() - box.left()) * span / box.width())

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().window())
        box = self._image_rect()
        if box.isEmpty():
            return
        image = self.detail if self.zoom > 1 and not self.detail.isNull() else self.image
        width = image.width() / self.zoom
        start = self.scroll.value() * image.width() / self.width_px
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawImage(box, image, QRectF(start, 0, width, image.height()))
        painter.setClipRect(box)
        scale = box.width() * self.zoom / self.width_px
        for i, x in enumerate(self.cuts):
            pos = round(box.left() + (x - self.scroll.value()) * scale)
            painter.setPen(QPen(QColor("#F6D667" if i == self.selected else "#6DC5FA"), 2 if i == self.selected else 1))
            painter.drawLine(pos, round(box.top()), pos, round(box.bottom()))
        if self.placing and self.hover_x is not None:
            pos = round(box.left() + (self.hover_x - self.scroll.value()) * scale)
            painter.setPen(QPen(QColor("#F6D667"), 1, Qt.DashLine))
            painter.drawLine(pos, round(box.top()), pos, round(box.bottom()))

    def mouseMoveEvent(self, event):
        self.hover_x = self._x_at(event.position())
        self.cursor_x_changed.emit(-1 if self.hover_x is None else self.hover_x)
        self.update()

    def leaveEvent(self, event):
        self.hover_x = None
        self.cursor_x_changed.emit(-1)
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        x = self._x_at(event.position())
        if self.placing and event.button() == Qt.LeftButton and x is not None:
            self.boundary_clicked.emit(x)

    def wheelEvent(self, event):
        self.change_zoom(1.55 if event.angleDelta().y() > 0 else 1 / 1.55, self._x_at(event.position()))
        event.accept()


class CutReviewDialog(QDialog):
    def __init__(self, records, start_name, reference_dir, minimum_width, parent, panorama_dir=None,
                 detection_pending=0):
        super().__init__(parent)
        self.records = records
        self.reference_dir = Path(reference_dir)
        self.panorama_dir = Path(panorama_dir) if panorama_dir is not None else None
        self.minimum_width = minimum_width
        self.change = None
        self.setWindowTitle("Проверка нарезки")
        self.resize(780, 650)
        layout = QVBoxLayout(self)
        if detection_pending:
            text = ("После сохранения проверки начнётся поиск дефектов." if detection_pending == 1
                    else f"До запуска поиска дефектов осталось проверить панорам: {detection_pending}.")
            layout.addWidget(QLabel(text))
        self.sources = ThemeComboBox()
        self.sources.addItems(records)
        self.sources.setCurrentText(start_name)
        layout.addWidget(self.sources)
        self.warnings = QPlainTextEdit()
        self.warnings.setReadOnly(True)
        self.warnings.setMaximumHeight(104)
        self.warnings.setAccessibleName("Замечания к меткам и границам")
        layout.addWidget(self.warnings)
        self.preview = CutPreview()
        layout.addWidget(self.preview)
        layout.addWidget(self.preview.scroll)
        zoom = QHBoxLayout()
        for text, callback in (("−", lambda: self.preview.change_zoom(.5)),
                               ("+", lambda: self.preview.change_zoom(2)),
                               ("Целиком", self.preview.reset_zoom)):
            button = QPushButton(text)
            button.clicked.connect(callback)
            zoom.addWidget(button)
        self.position = QLabel("X: —")
        zoom.addWidget(self.position)
        zoom.addStretch()
        layout.addLayout(zoom)
        self.note = QLabel("Колесо мыши меняет масштаб. Двойной щелчок по X позволяет ввести точное значение.")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.preview.cursor_x_changed.connect(lambda x: self.position.setText(f"X: {x} пкс" if x >= 0 else "X: —"))
        self.preview.boundary_clicked.connect(self._place_boundary)
        layout.addWidget(QLabel("Границы слева направо · X в пикселях панорамы"))
        self.bounds = QListWidget()
        layout.addWidget(self.bounds, 1)
        self.bounds.itemChanged.connect(self._refresh_overlay)
        self.bounds.currentRowChanged.connect(self._refresh_overlay)
        row = QHBoxLayout()
        self.add = QPushButton("Добавить границу")
        self.add.setCheckable(True)
        self.add.toggled.connect(self._add_boundary)
        self.remove = QPushButton("Удалить границу")
        self.remove.clicked.connect(self._remove_boundary)
        row.addWidget(self.add)
        row.addWidget(self.remove)
        row.addStretch()
        layout.addLayout(row)
        self.reason = QLineEdit()
        self.reason.setPlaceholderText("Причина подтверждения или изменения")
        self.reason.setMaxLength(500)
        layout.addWidget(self.reason)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Cancel).setText("Отменить поиск" if detection_pending else "Отмена")
        apply = buttons.addButton("Сохранить и запустить поиск" if detection_pending == 1 else "Сохранить проверку",
                                  QDialogButtonBox.AcceptRole)
        apply.clicked.connect(self._submit)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.sources.currentTextChanged.connect(self._load_source)
        self._load_source(self.sources.currentText())

    def _load_source(self, name):
        self.record = self.records[name]
        self.bounds.clear()
        size = self.record.get("size")
        self.bounds.setEnabled(bool(size))
        self.add.setEnabled(bool(size))
        self.remove.setEnabled(bool(size))
        warnings = self.record.get("warnings", [])
        state = "Проверено" if self.record.get("reviews") else "Требует проверки"
        details = "\n".join(warnings)
        self.warnings.setPlainText(f"{state}\n{details}" if details else "Замечаний при автоматической нарезке нет.")
        reference = self.record.get("reference")
        self.add.setChecked(False)
        source = self.panorama_dir / name if self.panorama_dir else None
        self.preview.set_source(self.reference_dir / reference if reference else None, source, size[0] if size else 0)
        for value in self.record.get("cuts_px", []):
            self._append(value)
        self.reason.clear()
        self._refresh_overlay()

    def _append(self, value):
        self.bounds.addItem(str(value))
        item = self.bounds.item(self.bounds.count() - 1)
        item.setFlags(item.flags() | Qt.ItemIsEditable)
        return item

    def _add_boundary(self, active):
        self.preview.set_placing(active)
        self.note.setText(
            "Щёлкните по панораме в месте разреза. Колесо увеличивает участок."
            if active else "Колесо мыши меняет масштаб. Двойной щелчок по X позволяет ввести точное значение."
        )
        if active and self.preview.image.isNull():
            self.add.setChecked(False)
            x, ok = QInputDialog.getInt(self, "Добавить границу", "Координата X, пкс", 0, 0, self.preview.width_px)
            if ok:
                self._place_boundary(x)

    def _place_boundary(self, x):
        values = self._positions()
        if values is None:
            self.note.setText("Исправьте нечисловую координату в списке границ.")
            return
        cuts = sorted([*values, x])
        try:
            validate_boundaries(self.preview.width_px, cuts, self.minimum_width)
        except ValueError:
            self.note.setText(f"X={x} слишком близко к другой границе или краю. Минимум {self.minimum_width} пкс.")
            return
        self.bounds.clear()
        for value in cuts:
            self._append(value)
        self.bounds.setCurrentRow(cuts.index(x))
        self.add.setChecked(False)
        self.note.setText(f"Граница добавлена при X={x} пкс.")
        self._refresh_overlay()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.add.isChecked():
            self.add.setChecked(False)
            event.accept()
            return
        super().keyPressEvent(event)

    def _remove_boundary(self):
        row = self.bounds.currentRow()
        if row >= 0:
            self.bounds.takeItem(row)
            self._refresh_overlay()

    def _positions(self):
        try:
            return [int(self.bounds.item(i).text()) for i in range(self.bounds.count())]
        except ValueError:
            return None

    def _refresh_overlay(self, *_):
        self.preview.cuts = self._positions() or []
        self.preview.selected = self.bounds.currentRow()
        self.preview.update()

    def _submit(self):
        reason = self.reason.text().strip()
        try:
            cuts = self._positions()
            if cuts is None or not reason:
                raise ValueError("Укажите целочисленные координаты и причину решения.")
            cuts.sort()
            size = self.record.get("size")
            if size and (cuts or self.record.get("tiles")):
                validate_boundaries(size[0], cuts, self.minimum_width)
        except ValueError as exc:
            QMessageBox.warning(self, "Проверка границ", str(exc))
            return
        self.change = self.sources.currentText(), cuts, reason
        self.accept()
