"""WorkerEXP widget palette and bundled line icons."""

from pathlib import Path

from PySide6.QtCore import QByteArray, QPointF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPalette, QPen, QPixmap, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QAbstractSpinBox, QComboBox, QDoubleSpinBox, QStyle, QStyleOptionComboBox, QStyleOptionSpinBox


PALETTES = {
    "dark": dict(
        background="#1E1E1E", panel="#252526", card="#252526", header="#2D2D30",
        field="#1E1E1E", button="#2D2D30", button_hover="#353537", border="#3C3C3C",
        text="#D4D4D4", muted="#8E8E93", disabled="#818186", scroll_handle="#555557",
        accent="#0E639C", hover="#1177BB", pressed="#10547F", on_accent="#F2F5F8",
        active="#283744", accent_text="#91B4D0", error="#D29F99", success="#9AB3A2",
        canvas="#181818", canvas_text="#A6A6AA", plot="#1E1E1E",
        viewport_canvas="#181818", viewport_text="#A6A6AA",
        plot_line="#638AA8", plot_fill="#385D79", level_low="#A0B2C0",
        level_high="#D5D5D6", clipped_area="#207E8992",
        defect_line="#DBB1A2", defect_fill="#20DBB1A2",
    ),
    "light": dict(
        background="#E6EAEF", panel="#E6EAEF", card="#EEF1F5", header="#E6EAEF",
        field="#EEF1F5", button="#F4F6F9", button_hover="#E2E7EE", border="#C5CCD6",
        text="#22272E", muted="#5C6570", disabled="#6A7380", scroll_handle="#A4AEBB",
        accent="#3B6E9C", hover="#315D85", pressed="#274B6B", on_accent="#F9FAFC",
        active="#D4E1EC", accent_text="#395F81", error="#884F4D", success="#496953",
        canvas="#5C6470", canvas_text="#EEF1F5", plot="#DCE1E8",
        viewport_canvas="#D5D8DC", viewport_text="#454B53",
        plot_line="#476884", plot_fill="#92AAC0", level_low="#233846",
        level_high="#40464D", clipped_area="#20818C99",
        defect_line="#965449", defect_fill="#20965449",
    ),
}

def native_palette(theme):
    """Match Qt-drawn controls, popup windows and text selection to the widget theme."""
    p = PALETTES[theme]
    palette = QPalette()
    roles = {
        QPalette.Window: "background", QPalette.WindowText: "text",
        QPalette.Base: "field", QPalette.AlternateBase: "card", QPalette.Text: "text",
        QPalette.Button: "button", QPalette.ButtonText: "text",
        QPalette.Highlight: "active", QPalette.HighlightedText: "text",
        QPalette.Link: "accent_text", QPalette.LinkVisited: "accent_text",
        QPalette.ToolTipBase: "card", QPalette.ToolTipText: "text",
        QPalette.PlaceholderText: "muted", QPalette.Mid: "border",
    }
    for role, token in roles.items():
        palette.setColor(role, QColor(p[token]))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        palette.setColor(QPalette.Disabled, role, QColor(p["disabled"]))
    return palette


ICONS = {
    "hand": '<path d="M7 12V6a1.5 1.5 0 0 1 3 0v5-7a1.5 1.5 0 0 1 3 0v7-6a1.5 1.5 0 0 1 3 0v7-4a1.5 1.5 0 0 1 3 0v7c0 4-2 6-6 6h-1c-2 0-3-1-4-2l-5-6a1.6 1.6 0 0 1 2-2l2 2z"/>',
    "open": '<path d="M2 7h7l2 2h11l-3 10H2zM2 7V5h7l2 2h8v2"/>',
    "save": '<path d="M4 3h13l3 3v15H4zM8 3v6h8V3M8 21v-7h8v7"/>',
    "cut": '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="m8 8 12 12M8 16 20 4"/>',
    "search": '<circle cx="10" cy="10" r="6"/><path d="m15 15 5 5"/>',
    "roi": '<path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5M9 12h6m-3-3v6"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="1"/>',
    "export": '<path d="M12 3v12m-5-5 5 5 5-5M4 17v4h16v-4"/>',
    "exit": '<path d="M13 4H4v16h9m-2-8h10m-4-4 4 4-4 4"/>',
    "report": '<path d="M5 3h10l4 4v14H5zM14 3v5h5M8 12h8m-8 4h8"/>',
    "refresh": '<path d="M20 8a8 8 0 1 0 0 8m0-12v5h-5"/>',
    "cw": '<path d="M20 8a8 8 0 1 0 0 8m0-12v5h-5"/>',
    "ccw": '<path d="M4 8a8 8 0 1 1 0 8M4 4v5h5"/>',
    "flip_h": '<path d="M12 3v18M3 8v8l5-4zm18 0v8l-5-4z"/>',
    "flip_v": '<path d="M3 12h18M8 3h8l-4 5zM8 21h8l-4-5z"/>',
    "invert": '<circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 1 0 16z" fill="currentColor"/>',
    "levels": '<path d="M3 19h18M5 16l4-7 4 4 6-8"/>',
    "check": '<path d="m5 12 4 4L19 6"/>',
    "chevron": '<path d="m6 9 6 6 6-6"/>',
}


def style_icon(widget, name, primary=False):
    widget.setProperty("iconName", name)
    widget.setProperty("iconOnAccent", primary)
    widget.setIconSize(QSize(17, 17))


def update_icons(window, theme):
    from PySide6.QtWidgets import QAbstractButton

    palette = PALETTES[theme]
    for widget in window.findChildren(QAbstractButton):
        name = widget.property("iconName")
        if not name:
            continue
        icon = QIcon()
        for mode, color in (
            (QIcon.Normal, palette["on_accent"] if widget.property("iconOnAccent") else palette["text"]),
            (QIcon.Disabled, palette["disabled"]),
        ):
            body = ICONS[name].replace("currentColor", color)
            svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
            renderer = QSvgRenderer(QByteArray(svg.encode()))
            for ratio in (1, 2):
                pixmap = QPixmap(18 * ratio, 18 * ratio)
                pixmap.fill(Qt.transparent)
                painter = QPainter(pixmap)
                renderer.render(painter)
                painter.end()
                pixmap.setDevicePixelRatio(ratio)
                icon.addPixmap(pixmap, mode)
        widget.setIcon(icon)


class ThemeComboBox(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        arrow = self.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxArrow, self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen(self.palette().color(QPalette.ButtonText), 1.4)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        x, y = arrow.center().x(), arrow.center().y()
        painter.drawLine(x - 3, y - 1, x, y + 2)
        painter.drawLine(x, y + 2, x + 3, y - 1)


class LevelSpinBox(QDoubleSpinBox):
    """Paint high-contrast arrows inside Qt's normal spin controls."""

    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionSpinBox()
        self.initStyleOption(option)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        flags = QAbstractSpinBox.StepEnabledFlag
        for control, step, direction in (
            (QStyle.SC_SpinBoxUp, flags.StepUpEnabled, -1),
            (QStyle.SC_SpinBoxDown, flags.StepDownEnabled, 1),
        ):
            rect = self.style().subControlRect(QStyle.CC_SpinBox, option, control, self)
            group = QPalette.Active if self.isEnabled() and option.stepEnabled & step else QPalette.Disabled
            pen = QPen(self.palette().color(group, QPalette.ButtonText), 1.7)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            x, y = rect.center().x() + .5, rect.center().y() + .5
            peak = QPointF(x, y + 1.8 * direction)
            painter.drawLine(QPointF(x - 4, y - 1.8 * direction), peak)
            painter.drawLine(peak, QPointF(x + 4, y - 1.8 * direction))


class LogHighlighter(QSyntaxHighlighter):
    def __init__(self, document, theme):
        super().__init__(document)
        self.theme = theme

    def highlightBlock(self, text):
        palette = PALETTES[self.theme]
        color = None
        if any(mark in text for mark in ("[ОШИБКА]", "✗", "❌", "Ошибка", "Не удалось")):
            color = palette["error"]
        elif any(mark in text for mark in ("✓", "✅", "успешно")):
            color = palette["success"]
        elif text.startswith(("[СИСТЕМА]", "[ДЕКОДЕР]", "[НАРЕЗКА]", "[ДЕТЕКЦИЯ]", "[ЭКСПОРТ]", "[ОТЧЁТ]", "[ROI]")):
            color = palette["accent_text"]
        if color:
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(color))
            self.setFormat(0, len(text.encode("utf-16-le")) // 2, fmt)


def configure_typography(app):
    family = app.property("workerexpFontFamily")
    if family is None:
        directory = Path(__file__).resolve().parent / "fonts"
        for weight in ("Regular", "SemiBold", "Bold"):
            QFontDatabase.addApplicationFont(str(directory / f"GolosText-{weight}.ttf"))
        families = QFontDatabase.families()
        family = next((name for name in ("Golos Text", "Noto Sans") if name in families), "DejaVu Sans")
        font = QFont(family)
        font.setPointSizeF(10.5)
        app.setFont(font)
        app.setProperty("workerexpFontFamily", family)
    return family


def stylesheet(theme, family):
    p = PALETTES[theme]
    return f"""
    QWidget {{ color: {p['text']}; font-family: '{family}'; font-size: 10.5pt; }}
    QMainWindow, QDialog, QWidget#workspace, QWidget#viewport_container,
    QWidget#log_container {{ background: {p['background']}; }}
    QWidget#left_panel, QWidget#right_panel, QFrame#stepper, QStatusBar {{ background: {p['panel']}; }}
    QFrame#header_bar,
    QMenuBar, QToolBar {{ background: {p['header']}; }}
    QFrame#header_bar, QFrame#stepper, QToolBar, QStatusBar {{ border: 1px solid {p['border']}; }}
    QToolBar {{ spacing: 3px; padding: 4px; }}
    QToolBar QPushButton {{ padding: 3px 5px; }}
    QToolBar::separator {{ width: 1px; background: {p['border']}; margin: 3px 4px; }}
    QMenuBar::item {{ padding: 5px 9px; }}
    QMenuBar::item:selected, QMenu::item:selected {{ background: {p['active']}; }}
    QMenu {{ background: {p['panel']}; border: 1px solid {p['border']}; padding: 4px; }}
    QMenu::item {{ padding: 6px 24px 6px 12px; }}
    QToolTip {{ background: {p['panel']}; color: {p['text']}; border: 1px solid {p['border']}; padding: 4px; }}
    QPushButton, QToolButton, QComboBox {{
        background: {p['button']}; border: 1px solid {p['border']}; border-radius: 5px;
        min-height: 21px; padding: 3px 7px;
    }}
    QPushButton:hover, QToolButton:hover, QComboBox:hover {{ border-color: {p['accent']}; background: {p['button_hover']}; }}
    QPushButton:checked, QToolButton:checked {{ background: {p['active']}; border-color: {p['accent']}; }}
    QPushButton#btn_primary, QPushButton#btn_detect {{ background: {p['accent']}; color: {p['on_accent']}; border-color: {p['accent']}; font-weight: 600; }}
    QPushButton#btn_primary:hover, QPushButton#btn_detect:hover {{ background: {p['hover']}; border-color: {p['hover']}; }}
    QPushButton#btn_primary:pressed, QPushButton#btn_detect:pressed {{ background: {p['pressed']}; border-color: {p['pressed']}; }}
    QPushButton:disabled, QPushButton#btn_primary:disabled, QPushButton#btn_detect:disabled,
    QComboBox:disabled {{ background: {p['field']}; color: {p['disabled']}; border-color: {p['border']}; }}
    QCheckBox:disabled {{ color: {p['disabled']}; }}
    QComboBox {{ padding-right: 19px; }}
    QComboBox::drop-down {{ width: 19px; border: none; }}
    QComboBox::down-arrow {{ width: 0; height: 0; }}
    QComboBox QAbstractItemView {{ background: {p['panel']}; selection-background-color: {p['active']}; selection-color: {p['text']}; }}
    QCheckBox {{ spacing: 6px; min-height: 19px; }}
    QCheckBox::indicator {{ width: 13px; height: 13px; border: 1px solid {p['muted']}; border-radius: 3px; background: {p['field']}; }}
    QCheckBox::indicator:checked {{ background: {p['accent']}; border-color: {p['accent']}; }}
    QCheckBox::indicator:disabled {{ border-color: {p['disabled']}; }}
    QSlider::groove:horizontal {{ height: 4px; border-radius: 2px; background: {p['border']}; }}
    QSlider::sub-page:horizontal {{ background: {p['accent']}; border-radius: 2px; }}
    QSlider::handle:horizontal {{ width: 12px; margin: -5px 0; border-radius: 6px; background: {p['accent']}; border: 1px solid {p['accent']}; }}
    QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{ background: {p['disabled']}; }}
    QTableWidget, QPlainTextEdit, QTextBrowser, QLineEdit {{
        background: {p['field']}; alternate-background-color: {p['panel']}; border: 1px solid {p['border']};
        border-radius: 4px; selection-background-color: {p['active']}; selection-color: {p['text']}; gridline-color: {p['border']};
    }}
    QHeaderView, QTableCornerButton::section {{ background: {p['header']}; }}
    QHeaderView::section {{ background: {p['header']}; color: {p['text']}; border: none; border-bottom: 1px solid {p['border']}; padding: 6px; }}
    QTableView::item {{ padding: 3px; }}
    QStatusBar QLabel, QFrame#stepper QPushButton {{ font-size: 9.5pt; }}
    QLabel[monospace="true"], QDoubleSpinBox#level_value {{
        font-size: 9pt;
    }}
    QAbstractScrollArea::corner {{ background: {p['background']}; }}
    QScrollArea {{ background: {p['panel']}; border: none; }}
    QScrollBar:vertical, QScrollBar:horizontal {{ background: {p['background']}; width: 9px; height: 9px; margin: 0; }}
    QScrollBar::handle {{ background: {p['scroll_handle']}; min-width: 24px; min-height: 24px; border-radius: 4px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
    QSplitter::handle {{ background: {p['border']}; }}
    QSplitter::handle:hover {{ background: {p['accent']}; }}
    QGroupBox {{ background: {p['card']}; border: 1px solid {p['border']}; border-radius: 6px; margin-top: 10px; padding-top: 5px; font-weight: 600; }}
    QGroupBox::title {{ background: {p['card']}; subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {p['text']}; }}
    QTabWidget::pane {{ background: {p['card']}; border: 1px solid {p['border']}; }}
    QTabBar::tab {{ padding: 5px 10px; background: {p['panel']}; color: {p['muted']}; }}
    QTabBar::tab:selected {{ border-bottom: 2px solid {p['accent']}; color: {p['text']}; }}
    QProgressBar {{ border: 0; background: {p['border']}; min-height: 4px; max-height: 4px; }}
    QProgressBar::chunk {{ background: {p['accent']}; }}
    QLabel#lbl_section_header, QLabel#lbl_panel_title {{ font-weight: 600; color: {p['text']}; }}
    QLabel#lbl_welcome_title {{ font-size: 24pt; font-weight: 600; }}
    QLabel#lbl_welcome_sub, QLabel#lbl_viewport_meta, QLabel#lbl_models_status,
    QLabel#lbl_corr_mode_readonly, QLabel#lbl_corr_mode_panoramas, QLabel#lbl_corr_mode_decoder {{ color: {p['muted']}; }}
    QPushButton[stepState="ready"] {{ color: {p['accent_text']}; }}
    QPushButton[stepState="active"] {{ color: {p['text']}; border-color: {p['accent']}; background: {p['active']}; }}
    QPushButton[stepState="pending"] {{ color: {p['muted']}; }}
    QDoubleSpinBox#level_value {{
        background: {p['field']}; border: 1px solid {p['border']}; border-radius: 4px;
        min-height: 32px; padding: 0 28px 0 5px;
    }}
    QDoubleSpinBox#level_value:focus {{ border-color: {p['accent']}; }}
    QDoubleSpinBox#level_value::up-button, QDoubleSpinBox#level_value::down-button {{
        subcontrol-origin: border; width: 25px; background: {p['header']};
        border-left: 1px solid {p['border']};
    }}
    QDoubleSpinBox#level_value::up-button {{ subcontrol-position: top right; border-top-right-radius: 4px; }}
    QDoubleSpinBox#level_value::down-button {{
        subcontrol-position: bottom right; border-bottom-right-radius: 4px; border-top: 1px solid {p['border']};
    }}
    QDoubleSpinBox#level_value::up-button:hover, QDoubleSpinBox#level_value::down-button:hover {{
        background: {p['button_hover']};
    }}
    QDoubleSpinBox#level_value::up-arrow, QDoubleSpinBox#level_value::down-arrow {{
        image: none; width: 0; height: 0;
    }}
    QLabel#station_brand {{ font-size: 15pt; font-weight: 700; padding: 2px 12px; }}
    QLabel#file_caption {{ font-weight: 600; font-size: 11pt; padding: 0 8px; }}
    QToolBar {{ spacing: 5px; padding: 5px 8px; }}
    QToolBar QPushButton {{ min-height: 26px; padding: 2px 8px; }}
    QPushButton#frame_arrow {{ font-size: 14pt; padding: 0 6px; }}
    QFrame#tool_rail, QFrame#level_deck {{ background: {p['panel']}; border: 1px solid {p['border']}; }}
    QFrame#tool_rail QPushButton {{ background: transparent; border: 1px solid transparent; padding: 0; }}
    QFrame#tool_rail QPushButton:hover, QFrame#tool_rail QPushButton:checked {{
        background: {p['active']}; border-color: {p['accent']};
    }}
    QFrame#level_deck QLabel[monospace="true"] {{ color: {p['accent_text']}; }}
    QLabel[deckTitle="true"] {{ font-size: 11pt; font-weight: 600; }}
    """
