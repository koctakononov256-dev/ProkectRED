"""Navigator for the corrected image in a WorkerEXP graphics view."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from ui_theme import PALETTES


class PanoramaOverview(QWidget):
    def __init__(self, view):
        super().__init__()
        self.view = view
        self.image = QImage()
        self._drag_region = None
        self._drag_offset = QPointF()
        self.setMinimumSize(132, 158)
        self.setToolTip("Нажмите или потяните, чтобы перейти к участку снимка")
        self.setAccessibleName("Навигатор по панораме")
        self.setCursor(Qt.CrossCursor)
        view.zoom_changed.connect(lambda _: self.update())
        for bar in (view.horizontalScrollBar(), view.verticalScrollBar()):
            bar.valueChanged.connect(lambda _: self.update())
            bar.rangeChanged.connect(lambda *_: self.update())

    def set_image(self, image):
        self._drag_region = None
        self.image = image
        self.update()

    def _regions(self):
        """Show a local context above a full-length locator on very long scans."""
        bounds = QRectF(self.rect()).adjusted(3, 17, -3, -3)
        scene = self.view.sceneRect()
        if self.image.isNull() or scene.isEmpty() or bounds.isEmpty():
            return []
        scale = min(bounds.width() / scene.width(), bounds.height() / scene.height())
        box = QRectF(0, 0, scene.width() * scale, scene.height() * scale)
        box.moveCenter(bounds.center())
        if box.height() >= bounds.height() / 3:
            return [(box, scene)]
        # Keep the full-length locator easy to hit even on very wide radiographs.
        box.setHeight(max(box.height(), 18))
        box.moveBottom(bounds.bottom())
        detail = bounds.adjusted(0, 0, 0, -box.height() - 17)
        width = min(scene.width(), scene.height() * detail.width() / detail.height())
        center = self.view.mapToScene(self.view.viewport().rect().center()).x()
        left = max(0., min(scene.width() - width, center - width / 2))
        return [(detail, QRectF(left, 0, width, scene.height())), (box, scene)]

    def paintEvent(self, event):
        p = QPainter(self)
        theme = PALETTES[self.view.theme]
        p.fillRect(self.rect(), QColor(theme['canvas']))
        scene = self.view.sceneRect()
        visible = self.view.mapToScene(self.view.viewport().rect()).boundingRect().intersected(scene)
        regions = self._regions()
        for index, (box, region) in enumerate(regions):
            sx, sy = self.image.width() / scene.width(), self.image.height() / scene.height()
            source = QRectF(region.x() * sx, region.y() * sy, region.width() * sx, region.height() * sy)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.setPen(QColor(theme['canvas_text']))
            label = "Вся панорама" if index == len(regions) - 1 else "Участок шва"
            top = 0 if not index else box.top() - 17
            p.drawText(QRectF(5, top, self.width() - 10, 16), Qt.AlignVCenter | Qt.AlignLeft, label)
            p.drawImage(box, self.image, source)
            area = visible.intersected(region)
            if area.isEmpty():
                continue
            sx, sy = box.width() / region.width(), box.height() / region.height()
            marker = QRectF(box.x() + (area.x() - region.x()) * sx,
                            box.y() + (area.y() - region.y()) * sy,
                            max(2, area.width() * sx), max(2, area.height() * sy))
            p.setPen(QPen(QColor(theme['canvas']), 3))
            p.drawRect(marker)
            p.setPen(QPen(QColor(theme['accent_text']), 1.5))
            p.drawRect(marker)

    def _center(self, pos):
        if self._drag_region is not None:
            box, region = self._drag_region
            if not box.isEmpty():
                x = region.x() + (pos.x() - box.x()) * region.width() / box.width()
                y = region.y() + (pos.y() - box.y()) * region.height() / box.height()
                self.view.centerOn(QPointF(x, y) + self._drag_offset)
                return

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._drag_region = next((pair for pair in self._regions() if pair[0].contains(event.position())), None)
            self._drag_offset = QPointF()
            if self._drag_region is not None:
                box, region = self._drag_region
                position = event.position()
                point = QPointF(region.x() + (position.x() - box.x()) * region.width() / box.width(),
                                region.y() + (position.y() - box.y()) * region.height() / box.height())
                visible = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
                if visible.contains(point):
                    self._drag_offset = visible.center() - point
            self._center(event.position())

    def mouseReleaseEvent(self, event):
        self._drag_region = None

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            self._center(event.position())
