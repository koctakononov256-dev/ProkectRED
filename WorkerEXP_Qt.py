
# ==============================================================================
# ЧАСТЬ 0: ИМПОРТЫ, ЗАЩИТА ОТ КОНФЛИКТА QT/OPENCV И КОНСТАНТЫ
# ==============================================================================
import os
import sys
import time
import json
import shutil
import math
import random
import multiprocessing
import struct
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
from datetime import datetime
from uuid import uuid4

# Отдельный профиль экспериментальной копии.
APP_WORKSPACE_DIR = os.path.expanduser('~/.WorkerEXP-model-dev')

# Отключаем сетевые проверки и автоустановку Ultralytics (важно для закрытых контуров РЕД ОС)
os.environ.setdefault('YOLO_OFFLINE', 'true')
os.environ.setdefault('ULTRALYTICS_AUTOINSTALL', 'false')
os.environ.setdefault('HUB_SDK_DISABLE', '1')
os.environ.setdefault('YOLO_CONFIG_DIR', os.path.join(APP_WORKSPACE_DIR, '_ultralytics_cfg'))

# Импортируем PySide6 ДО cv2, чтобы загрузились родные библиотеки Qt6
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QSize, QRectF, QRect, QPointF, QPoint, QVariantAnimation, QEasingCurve, QSettings, QUrl
from PySide6.QtGui import (
    QImage, QPixmap, QIcon, QAction, QFont, QColor, QPainter,
    QPen, QBrush, QPolygonF, QKeySequence, QShortcut, QTransform, QDesktopServices
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QLabel, QPushButton, QCheckBox, QSlider,
    QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QPlainTextEdit, QProgressBar, QFileDialog, QDialog, QMessageBox,
    QToolBar, QStatusBar, QFrame, QScrollArea, QGraphicsView,
    QGraphicsScene, QGraphicsPixmapItem,
    QTabWidget, QTextBrowser, QSizePolicy, QRubberBand, QGroupBox,
    QDialogButtonBox
)

from panorama_overview import PanoramaOverview
from cut_review import CutReviewDialog
from ui_theme import (
    LevelSpinBox, LogHighlighter, PALETTES, ThemeComboBox, configure_typography,
    native_palette, style_icon, stylesheet, update_icons,
)

import numpy as np
from PIL import Image as PILImage
import cv2

# Очищаем переменные окружения OpenCV Qt во избежание конфликта плагинов xcb
for _qt_var in ('QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH'):
    if _qt_var in os.environ and 'cv2' in os.environ[_qt_var]:
        os.environ.pop(_qt_var, None)

from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG
import torch

from report_generator import generate_protocol, read_detections
from word_protocol import generate_word_protocol
from work_records import (
    CUT_FILE, PANORAMA_FILE, DETECTION_FILE, REVIEW_FILE, REVIEW_STATUSES,
    export_manifest, file_identity, marker_warnings, orient_point, read_record,
    review_key, source_key, utc_now, validate_boundaries, write_record,
)

# Определяем базовую директорию (рядом со скриптом или собранным ELF-бинарником)
if getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Статичные папки для моделей (сохраняются между сессиями)
DIR_DIGIT_MODEL = os.path.join(BASE_DIR, '04_digit_model')
DIR_DEFECT_MODEL = os.path.join(BASE_DIR, '08_defect_model')

# Рабочая директория приложения (скрытая папка пользователя для изоляции сессий)
os.makedirs(APP_WORKSPACE_DIR, exist_ok=True)
os.makedirs(DIR_DIGIT_MODEL, exist_ok=True)
os.makedirs(DIR_DEFECT_MODEL, exist_ok=True)

# Идентификатор текущей сессии
SESSION_ID = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
CURRENT_SESSION_DIR = os.path.join(APP_WORKSPACE_DIR, SESSION_ID)

# Временные папки ВНУТРИ текущей сессии
DIR_DEFECT_PANORAMAS = os.path.join(CURRENT_SESSION_DIR, '05_defect_panoramas')
DIR_DEFECT_TILES = os.path.join(CURRENT_SESSION_DIR, '06_defect_tiles')
DIR_DETECTION = os.path.join(CURRENT_SESSION_DIR, '09_detection_results')
DIR_CACHE = os.path.join(CURRENT_SESSION_DIR, '_cache')

SESSION_DIRS = [
    DIR_DEFECT_PANORAMAS,
    DIR_DEFECT_TILES,
    DIR_DETECTION,
    DIR_CACHE,
]


def update_session_globals(session_name: str):
    """Переключает глобальные пути на выбранную или новую сессию."""
    global SESSION_ID, CURRENT_SESSION_DIR, DIR_DEFECT_PANORAMAS, DIR_DEFECT_TILES, DIR_DETECTION, DIR_CACHE, SESSION_DIRS
    SESSION_ID = session_name
    CURRENT_SESSION_DIR = os.path.join(APP_WORKSPACE_DIR, session_name)
    DIR_DEFECT_PANORAMAS = os.path.join(CURRENT_SESSION_DIR, '05_defect_panoramas')
    DIR_DEFECT_TILES = os.path.join(CURRENT_SESSION_DIR, '06_defect_tiles')
    DIR_DETECTION = os.path.join(CURRENT_SESSION_DIR, '09_detection_results')
    DIR_CACHE = os.path.join(CURRENT_SESSION_DIR, '_cache')
    SESSION_DIRS = [DIR_DEFECT_PANORAMAS, DIR_DEFECT_TILES, DIR_DETECTION, DIR_CACHE]


def ensure_workspace_dirs():
    """Создает структуру папок для текущей сессии."""
    for d in SESSION_DIRS:
        os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(DIR_DEFECT_TILES, '_preview'), exist_ok=True)
    os.makedirs(os.path.join(DIR_DEFECT_TILES, '_yolo_preview'), exist_ok=True)


def cleanup_session_data():
    """Штатное удаление файлов сессии (при выходе без сохранения или после экспорта)."""
    if os.path.exists(CURRENT_SESSION_DIR):
        try:
            shutil.rmtree(CURRENT_SESSION_DIR)
            print(f"[CLEANUP] Сессия {SESSION_ID} успешно очищена.")
        except Exception as ex:
            print(f"[CLEANUP] Не удалось удалить {CURRENT_SESSION_DIR}: {ex}")


def cleanup_old_sessions():
    """Очистка старых сессий (старше 7 дней) и пустых технических папок."""
    now = time.time()
    for d in os.listdir(APP_WORKSPACE_DIR):
        if d.startswith('session_') and d != SESSION_ID:
            path = os.path.join(APP_WORKSPACE_DIR, d)
            if not os.path.isdir(path):
                continue
            try:
                has_files = any(len(files) > 0 for _, _, files in os.walk(path))
                if not has_files or (os.stat(path).st_mtime < now - 7 * 86400):
                    shutil.rmtree(path, ignore_errors=True)
            except Exception:
                pass


IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
SOURCE_EXTENSIONS = IMAGE_EXTENSIONS | {'.dcm', '.dicom', '.dic'}
PANORAMA_SETTINGS = (
    'rotation_deg', 'invert', 'flip_v', 'flip_h', 'use_clahe', 'gamma_pct',
    'clip_limit', 'black_pct', 'white_pct', 'dead_pixel_filter', 'detail_filter_mode',
)
FRAME_SETTINGS = PANORAMA_SETTINGS + ('hist_log_scale', 'highlight_black', 'highlight_white', 'lut_mode')


def _image_names(folder):
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if os.path.splitext(entry.name)[1].lower() in IMAGE_EXTENSIONS and entry.is_file():
                    yield entry.name
    except FileNotFoundError:
        return


def image_paths(folder):
    directory = Path(folder)
    return [directory / name for name in sorted(_image_names(folder))]


def _image_count(folder):
    return sum(1 for _ in _image_names(folder))


def check_cancelled(event):
    if event.is_set():
        raise InterruptedError("Операция отменена")


def publish_directory(staged, target):
    """Replace a completed stage and restore the previous files if publishing fails."""
    backup = staged.parent / 'previous'
    if target.exists():
        target.rename(backup)
    try:
        staged.rename(target)
    except OSError:
        if backup.exists():
            backup.rename(target)
        raise


def _imread_unicode(path: str, flags: int = cv2.IMREAD_COLOR):
    """Надёжное чтение изображения с поддержкой не-ASCII (кириллических) путей."""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, flags)
    except Exception:
        return None


def _imwrite_unicode(path: str, img: np.ndarray, params=None) -> bool:
    """Надёжная запись изображения с поддержкой кириллических путей и проверкой результата."""
    try:
        ext = os.path.splitext(path)[1] or '.jpg'
        ok, encoded = cv2.imencode(ext, img, params or [])
        if not ok:
            return False
        encoded.tofile(path)
        return True
    except Exception:
        return False


def _get_clean_linux_env():
    clean_env = os.environ.copy()
    for var in ('QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'LD_LIBRARY_PATH'):
        clean_env.pop(var, None)
    return clean_env


def open_system_folder(path: str):
    """Открывает папку в системном файловом менеджере ОС."""
    try:
        os.makedirs(path, exist_ok=True)
        if os.name == 'nt':
            os.startfile(path)
        else:
            subprocess.Popen(
                ['xdg-open', os.path.abspath(path)],
                env=_get_clean_linux_env(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception as ex:
        print(f"Не удалось открыть папку {path}: {ex}")


# ==============================================================================
# ЧАСТЬ 0.1: КЭШ МОДЕЛЕЙ + OCR (ПОТОКОБЕЗОПАСНЫЙ)
# ==============================================================================
_MODEL_LOCK = threading.Lock()
_MODEL_CACHE = {}
_OCR_CACHE = {'reader': None}


def get_yolo(model_path):
    with _MODEL_LOCK:
        if model_path not in _MODEL_CACHE:
            _MODEL_CACHE[model_path] = YOLO(model_path)
        return _MODEL_CACHE[model_path]


def invalidate_yolo_cache(model_path: str):
    with _MODEL_LOCK:
        _MODEL_CACHE.pop(model_path, None)


def install_yolo_weights(source: Path, target: Path, cancel):
    check_cancelled(cancel)
    if source.resolve() == target.resolve():
        invalidate_yolo_cache(str(target))
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.weights-', dir=target.parent) as tmp:
        staged = Path(tmp) / 'best.pt'
        shutil.copy2(source, staged)
        check_cancelled(cancel)
        model = YOLO(str(staged))
        sample = np.zeros((64, 64, 3), dtype=np.uint8)
        results = model.predict(sample, imgsz=64, device='cpu', save=False, verbose=False)
        if len(results) != 1 or results[0].boxes is None:
            raise ValueError('Модель должна возвращать рамки объектов.')

        previous = target.with_name('best.previous.pt')
        staged_previous = Path(tmp) / previous.name
        if target.is_file():
            shutil.copy2(target, staged_previous)
        check_cancelled(cancel)
        if staged_previous.is_file():
            staged_previous.replace(previous)
        staged.replace(target)
        invalidate_yolo_cache(str(target))
    return target


def get_ocr():
    with _MODEL_LOCK:
        if _OCR_CACHE['reader'] is None:
            import easyocr
            ocr_model_dir = os.path.join(DIR_DIGIT_MODEL, 'ocr_weights')
            os.makedirs(ocr_model_dir, exist_ok=True)
            # Для мерного пояса распознаются только цифры (allowlist='0123456789'),
            # поэтому загружаем только компактную модель 'en' без лишней cyrillic_g2.
            _OCR_CACHE['reader'] = easyocr.Reader(
                ['en'],
                gpu=torch.cuda.is_available(),
                download_enabled=False,
                model_storage_directory=ocr_model_dir,
                verbose=False,
            )
        return _OCR_CACHE['reader']


def _find_digit_model():
    candidates = [
        os.path.join(DIR_DIGIT_MODEL, 'best.pt'),
        os.path.join(DIR_DIGIT_MODEL, 'runs', 'digit_train', 'weights', 'best.pt'),
        os.path.join(BASE_DIR, 'digit_best.pt'),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def _find_defect_model():
    candidates = [
        os.path.join(DIR_DEFECT_MODEL, 'best.pt'),
        os.path.join(DIR_DEFECT_MODEL, 'runs', 'defect_train', 'weights', 'best.pt'),
        os.path.join(BASE_DIR, 'best_model.pt'),
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def _read_defect_imgsz(config_path):
    try:
        data = json.loads(config_path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError(f"Не удалось прочитать настройки модели дефектов ({config_path}): {exc}") from exc

    size = data.get('imgsz', data.get('imgsize')) if isinstance(data, dict) else None
    if type(size) is int and size > 0:
        return size
    if isinstance(size, list) and len(size) == 2 and all(type(value) is int and value > 0 for value in size):
        return tuple(size)
    raise ValueError(f"{config_path}: укажите imgsz (или imgsize) как целое число > 0 "
                     "либо [высота, ширина] из двух таких чисел.")


# ==============================================================================
# ЧАСТЬ 1: ЯДРО ДЕКОДЕРА И РАДИОГРАФИЧЕСКОЙ ОБРАБОТКИ (СТАНДАРТ DISOFT 64)
# ==============================================================================
MAX_FRAMES_IN_MEMORY = 100


class DicomDecoderCore:
    @staticmethod
    def _read_dicom_with_pydicom(file_path):
        """Стандартное чтение DICOM через pydicom (если установлен в окружении)."""
        try:
            import pydicom
        except ImportError:
            return None

        ds = pydicom.dcmread(file_path, force=True)
        if 'PixelData' not in ds:
            return None
        arr = ds.pixel_array
        photometric = str(getattr(ds, 'PhotometricInterpretation', '')).strip().upper()
        bits_stored = int(getattr(ds, 'BitsStored', 16 if arr.dtype.itemsize >= 2 else 8))

        def _normalize_frame(frame: np.ndarray) -> np.ndarray:
            if frame.ndim == 3 and frame.shape[-1] >= 3:
                frame = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_RGB2GRAY)
            elif frame.ndim == 3 and frame.shape[-1] == 1:
                frame = frame[:, :, 0]
            if photometric == 'MONOCHROME1':
                top = -1 if np.issubdtype(frame.dtype, np.signedinteger) else (1 << bits_stored) - 1
                frame = (top - frame.astype(np.int64)).astype(frame.dtype)
            return np.ascontiguousarray(frame)

        if arr.ndim == 2:
            return [_normalize_frame(arr)]
        if arr.ndim == 3:
            # Может быть (N, H, W) для многокадрового или (H, W, C) для RGB
            samples_per_pixel = int(getattr(ds, 'SamplesPerPixel', 1))
            if samples_per_pixel >= 3 and arr.shape[-1] == samples_per_pixel:
                return [_normalize_frame(arr)]
            return [_normalize_frame(arr[i]) for i in range(arr.shape[0])]
        if arr.ndim == 4:
            return [_normalize_frame(arr[i]) for i in range(arr.shape[0])]
        return None

    @staticmethod
    def _read_dicom_raw_fallback(file_path):
        """Резервный байтовый парсер (для нестандартных многокадровых DICOM или без pydicom)."""
        with open(file_path, 'rb') as f:
            data = f.read()

        valid_vrs = {
            'AE', 'AS', 'AT', 'CS', 'DA', 'DS', 'DT', 'FL', 'FD', 'IS', 'LO', 'LT',
            'OB', 'OD', 'OF', 'OL', 'OW', 'PN', 'SH', 'SL', 'SQ', 'SS', 'ST', 'TM',
            'UC', 'UI', 'UL', 'UN', 'UR', 'US', 'UT',
        }
        long_vrs = {'OB', 'OW', 'OL', 'OD', 'OF', 'SQ', 'UT', 'UC', 'UR', 'UN'}

        def find_tags(buf, group, element, start=0):
            tag = struct.pack('<HH', group, element)
            results = []
            pos = buf.find(tag, start)
            while pos != -1:
                if pos + 8 <= len(buf):
                    vr_raw = buf[pos + 4:pos + 6]
                    try:
                        vr = vr_raw.decode('ascii')
                    except UnicodeDecodeError:
                        vr = ''
                    if vr in valid_vrs:
                        if vr in long_vrs:
                            if pos + 12 <= len(buf):
                                length = struct.unpack('<I', buf[pos + 8:pos + 12])[0]
                                vp = pos + 12
                                if length == 0xFFFFFFFF or vp + length <= len(buf):
                                    results.append((vr, length, vp))
                        else:
                            length = struct.unpack('<H', buf[pos + 6:pos + 8])[0]
                            vp = pos + 8
                            if vp + length <= len(buf):
                                results.append((vr, length, vp))
                pos = buf.find(tag, pos + 1)
            return results

        transfer = find_tags(data, 0x0002, 0x0010)
        if transfer:
            _, length, start = transfer[0]
            syntax = data[start:start + length].rstrip(b'\x00 ').decode('ascii', errors='replace')
            if syntax != '1.2.840.10008.1.2.1':
                raise ValueError("Для этой кодировки DICOM требуется поддержка pydicom")
        rows_tags = find_tags(data, 0x0028, 0x0010)
        cols_tags = find_tags(data, 0x0028, 0x0011)
        pixel_tags = find_tags(data, 0x7FE0, 0x0010)
        if any(length == 0xFFFFFFFF for _, length, _ in pixel_tags):
            raise ValueError("Для сжатого DICOM требуется декодер соответствующей кодировки")
        if not pixel_tags or not rows_tags or not cols_tags:
            raise ValueError("Не найдены обязательные теги Rows/Columns/PixelData")

        def read_val(tags):
            vals = []
            for _, length, vp in tags:
                if length == 2:
                    vals.append(struct.unpack('<H', data[vp:vp + 2])[0])
                elif length == 4:
                    vals.append(struct.unpack('<I', data[vp:vp + 4])[0])
                elif 0 < length <= 8:
                    vals.append(int.from_bytes(data[vp:vp + length], 'little'))
            return vals

        rows_vals = read_val(rows_tags)
        cols_vals = read_val(cols_tags)

        bits_tags = find_tags(data, 0x0028, 0x0100)
        bits = 16
        if bits_tags:
            _, length, vp = bits_tags[0]
            bits = (
                struct.unpack('<H', data[vp:vp + 2])[0]
                if length == 2
                else int.from_bytes(data[vp:vp + length], 'little')
            )
        bits_stored_tags = find_tags(data, 0x0028, 0x0101)
        bits_stored = bits
        if bits_stored_tags:
            _, length, vp = bits_stored_tags[0]
            if length == 2:
                bits_stored = struct.unpack('<H', data[vp:vp + 2])[0]

        representation = read_val(find_tags(data, 0x0028, 0x0103))
        signed = bool(representation and representation[0] == 1)
        if bits not in (8, 16) or not 1 <= bits_stored <= bits:
            raise ValueError("Резервный декодер поддерживает 8- и 16-битные целочисленные кадры")
        dtype = np.dtype('<u2' if bits == 16 else 'u1')
        bpp = max(1, bits // 8)

        photo_tags = find_tags(data, 0x0028, 0x0004)
        photometric = None
        if photo_tags:
            _, length, vp = photo_tags[0]
            photometric = data[vp:vp + length].decode('ascii', errors='ignore').strip().upper()

        n_frames_tag = find_tags(data, 0x0028, 0x0008)
        n_frames_declared = 1
        if n_frames_tag:
            _, length, vp = n_frames_tag[0]
            try:
                n_frames_declared = max(1, int(data[vp:vp + length].decode('ascii', errors='ignore').strip()))
            except ValueError:
                n_frames_declared = 1

        def _apply_photo(arr: np.ndarray) -> np.ndarray:
            if signed or bits_stored < bits:
                values = arr.astype(np.int32) & ((1 << bits_stored) - 1)
                if signed:
                    sign = 1 << (bits_stored - 1)
                    values = (values ^ sign) - sign
                arr = values.astype((np.int16 if bits == 16 else np.int8) if signed else dtype)
            if photometric == 'MONOCHROME1':
                top = -1 if signed else (1 << bits_stored) - 1
                arr = (top - arr.astype(np.int32)).astype(arr.dtype)
            return arr

        images = []
        if len(pixel_tags) == 1 and n_frames_declared > 1:
            # Стандартный многокадровый DICOM: все кадры подряд в одном теге PixelData
            r, c = rows_vals[0], cols_vals[0]
            _, _, pixel_start = pixel_tags[0]
            frame_bytes = r * c * bpp
            for i in range(n_frames_declared):
                off = pixel_start + i * frame_bytes
                if off + frame_bytes > len(data):
                    break
                arr = np.frombuffer(data[off:off + frame_bytes], dtype=dtype).reshape((r, c)).copy()
                images.append(_apply_photo(arr))
        else:
            count = min(len(rows_vals), len(cols_vals), len(pixel_tags))
            if not (len(rows_vals) == len(cols_vals) == len(pixel_tags)):
                # В файлах с вложенными/побочными тегами берём согласованный минимум
                if count == 0:
                    raise ValueError("Количество тегов Rows/Columns/PixelData не совпадает")
            for i in range(count):
                _, _, pixel_start = pixel_tags[i]
                pixel_bytes = (
                    data[pixel_start:pixel_tags[i + 1][2]]
                    if i + 1 < len(pixel_tags)
                    else data[pixel_start:]
                )
                expected = rows_vals[i] * cols_vals[i] * bpp
                if expected <= 0 or len(pixel_bytes) < expected:
                    continue
                arr = np.frombuffer(pixel_bytes[:expected], dtype=dtype).reshape(
                    (rows_vals[i], cols_vals[i])
                ).copy()
                images.append(_apply_photo(arr))

        if not images:
            raise RuntimeError("Не удалось извлечь ни одного изображения")
        return images

    @classmethod
    def read_dicom_multiframe(cls, file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Файл не найден: {file_path}")
        try:
            imgs = cls._read_dicom_with_pydicom(file_path)
            if imgs:
                return imgs
        except Exception:
            pass
        return cls._read_dicom_raw_fallback(file_path)

    @staticmethod
    def read_pil_multiframe(file_path):
        images = []
        with PILImage.open(file_path) as img:
            n = getattr(img, 'n_frames', 1)
            for i in range(n):
                try:
                    img.seek(i)
                except EOFError:
                    break
                frame = np.array(img)
                if frame.ndim == 3:
                    if frame.shape[2] >= 3:
                        frame = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_RGB2GRAY)
                    elif frame.shape[2] == 1:
                        frame = frame[:, :, 0]
                images.append(frame)
        if not images:
            raise RuntimeError("Не удалось прочитать ни одного кадра")
        return images

    @staticmethod
    def is_dicom(raw):
        return len(raw) > 132 and raw[128:132] == b'DICM'

    @classmethod
    def load_images_from_path(cls, path):
        ext = os.path.splitext(path)[1].lower()
        with open(path, 'rb') as f:
            raw = f.read()
        dicom_ext = ext in ('.dcm', '.dicom', '.dic')
        if dicom_ext or cls.is_dicom(raw):
            try:
                return cls.read_dicom_multiframe(path), raw
            except Exception:
                if not dicom_ext:
                    raise
                return cls.read_pil_multiframe(path), None
        return cls.read_pil_multiframe(path), None

    @staticmethod
    def orient_array(arr: np.ndarray, rotation_deg=0, flip_v=False, flip_h=False) -> np.ndarray:
        """Применяет только геометрические повороты и отражения к массиву."""
        if arr.ndim == 3:
            if arr.shape[2] == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            elif arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        if rotation_deg:
            k = (rotation_deg // 90) % 4
            if k:
                arr = np.rot90(arr, -k)
        if flip_v:
            arr = np.flipud(arr)
        if flip_h:
            arr = np.fliplr(arr)
        return arr

    @staticmethod
    def measurement_plane(arr, dead_pixel_filter=False, invert=False):
        """Pixel values used by the window, histogram and densitometer."""
        if dead_pixel_filter:
            if arr.dtype not in (np.uint8, np.uint16, np.float32):
                arr = arr.astype(np.float32)
            arr = cv2.medianBlur(np.ascontiguousarray(arr), 3)
        if invert:
            if np.issubdtype(arr.dtype, np.signedinteger):
                arr = arr.astype(np.float32)
            arr = arr.max() - arr
        return arr

    @classmethod
    def apply_corrections(
        cls,
        arr: np.ndarray,
        rotation_deg: int = 0,
        invert: bool = True,
        flip_v: bool = False,
        flip_h: bool = False,
        use_clahe: bool = True,
        gamma_pct: int = 100,
        clip_limit: float = 3.0,
        black_pct: float = 0.0,
        white_pct: float = 100.0,
        dead_pixel_filter: bool = False,
        detail_filter_mode: int = 0,
        return_clip_masks: bool = False,
        signal_range=None,
    ):
        """
        Полный радиографический конвейер (Дисофт64 + DISOFT 3.0.5):
        1. Геометрия (Поворот, Отражения)
        2. Фильтр битых пикселей (Медианный 3x3 на 16-битной матрице)
        3. Инверсия (Позитив <-> Негатив)
        4. Оконное преобразование уровней [Уровень чёрного .. Уровень белого]
        5. Нелинейная гамма-коррекция
        6. Адаптивная эквализация CLAHE
        7. Фильтры детализации 1 / 2 (Нерезкое маскирование и контуры дефектов)
        """
        arr = cls.orient_array(arr, rotation_deg=rotation_deg, flip_v=flip_v, flip_h=flip_h)

        arr_f = cls.measurement_plane(arr, dead_pixel_filter, invert).astype(np.float32, copy=False)
        mn, mx = signal_range if signal_range is not None else (float(arr_f.min()), float(arr_f.max()))
        span = mx - mn

        if span > 0:
            low_val = mn + span * (black_pct / 100.0)
            high_val = mn + span * (white_pct / 100.0)
            if high_val <= low_val:
                high_val = low_val + 1.0

            if return_clip_masks:
                low_mask = arr_f <= low_val
                high_mask = arr_f >= high_val
            else:
                low_mask = None
                high_mask = None

            norm = (arr_f - low_val) / (high_val - low_val)
            norm = np.clip(norm, 0.0, 1.0)
        else:
            norm = np.zeros_like(arr_f, dtype=np.float32)
            low_mask = np.zeros(arr_f.shape, dtype=bool) if return_clip_masks else None
            high_mask = np.zeros(arr_f.shape, dtype=bool) if return_clip_masks else None

        gamma = gamma_pct / 100.0
        if gamma != 1.0 and gamma > 0:
            norm = np.power(norm, 1.0 / gamma)

        arr8 = (norm * 255.0).astype(np.uint8)

        if use_clahe:
            clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
            arr8 = clahe.apply(arr8)

        # Фильтры детализации (как кнопка «Фильтр 1 / 2» в DISOFT 3.0.5)
        if detail_filter_mode == 1:
            # Фильтр 1: Мягкое нерезкое маскирование (Unsharp Mask)
            blur = cv2.GaussianBlur(arr8, (0, 0), sigmaX=1.5)
            arr8 = cv2.addWeighted(arr8, 1.45, blur, -0.45, 0)
        elif detail_filter_mode == 2:
            # Фильтр 2: Высокочастотное усиление мелких пор, трещин и проволок ИКЧ
            blur = cv2.GaussianBlur(arr8, (0, 0), sigmaX=2.2)
            arr8 = cv2.addWeighted(arr8, 1.95, blur, -0.95, 0)

        if return_clip_masks:
            return arr8, low_mask, high_mask
        return arr8

    @staticmethod
    def apply_lut_and_clipping_overlay(
        arr8: np.ndarray,
        lut_mode: int = 0,
        highlight_black: bool = False,
        highlight_white: bool = False,
        low_mask: np.ndarray | None = None,
        high_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Накладывает экранную палитру (LUT) и сине-красную индикацию отсечения уровней
        (ТОЛЬКО для отображения на экране, не затрагивает сохраняемые файлы для ИИ).
        """
        if lut_mode == 0 and not highlight_black and not highlight_white:
            return arr8

        if lut_mode == 1:
            # Плёночный тёплый оттенок (Сепия / Негатоскоп)
            bgr = cv2.applyColorMap(arr8, cv2.COLORMAP_BONE)
        elif lut_mode == 2:
            # Тепловая карта (Jet)
            bgr = cv2.applyColorMap(arr8, cv2.COLORMAP_JET)
        elif lut_mode == 3:
            # Спектральная карта (Turbo)
            bgr = cv2.applyColorMap(arr8, cv2.COLORMAP_TURBO)
        elif lut_mode == 4:
            # Высокий контраст утонений (Inferno)
            bgr = cv2.applyColorMap(arr8, cv2.COLORMAP_INFERNO)
        else:
            bgr = cv2.cvtColor(arr8, cv2.COLOR_GRAY2BGR)

        # Подсветка уровня чёрного (Синий: BGR = 255, 70, 0)
        if highlight_black and low_mask is not None:
            bgr[low_mask] = (255, 70, 0)

        # Подсветка уровня белого (Красный: BGR = 0, 0, 255)
        if highlight_white and high_mask is not None:
            bgr[high_mask] = (0, 0, 255)

        return bgr

    @staticmethod
    def to_pil(arr):
        if arr.dtype == np.uint8:
            a8 = arr
        else:
            mn, mx = arr.min(), arr.max()
            a8 = (
                ((arr - mn) / (mx - mn) * 255).astype(np.uint8)
                if mx > mn
                else np.zeros_like(arr, dtype=np.uint8)
            )
        return PILImage.fromarray(a8).convert('L')


# ==============================================================================
# ЧАСТЬ 2: НАРЕЗЧИК ПО ЦИФРАМ
# ==============================================================================
class DigitBasedTiler:
    WINDOW_SIZE = 640
    WINDOW_OVERLAP = 200
    MIN_CONF = 0.25
    MIN_MARKER_W = 15
    MIN_MARKER_H = 25
    TOP_HALF_FRACTION = 0.45
    Y_CLUSTER_THRESHOLD = 0.08
    X_MERGE_GAP = 10
    RANSAC_ITERS = 300
    RANSAC_INLIER_TOL_FRAC = 0.35
    MIN_TILE_WIDTH = 20
    GROUP_SIZE = 3
    MARKER_STEP_MM = 100

    def __init__(self, model_path=None, input_dir=None, output_dir=None,
                 log_callback=None, cancel_event=None):
        self.model_path = model_path or os.path.join(DIR_DIGIT_MODEL, 'best.pt')
        self.input_dir = input_dir or DIR_DEFECT_PANORAMAS
        self.output_dir = output_dir or DIR_DEFECT_TILES
        self.log_callback = log_callback
        self.cancel_event = cancel_event
        self.model = None
        self.ocr = None
        self.cut_records = {}

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, '_preview'), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, '_yolo_preview'), exist_ok=True)

    def _is_cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    def log(self, msg):
        print(msg)
        if self.log_callback:
            try:
                self.log_callback(msg)
            except Exception:
                pass

    def load_yolo(self):
        candidates = [self.model_path, _find_digit_model()]
        found = None
        for c in candidates:
            if c and os.path.exists(c):
                found = c
                break
        if not found:
            raise FileNotFoundError('Модель цифр не найдена.')
        self.model_path = found
        self.model = get_yolo(self.model_path)
        self.log(f'  YOLO загружен: {self.model_path} · вход {self.WINDOW_SIZE} × {self.WINDOW_SIZE}')

    def load_ocr(self):
        if self.ocr is not None:
            return
        try:
            self.ocr = get_ocr()
            self.log(f'  EasyOCR загружен (gpu={torch.cuda.is_available()})')
        except Exception:
            self.log('  ⚠ EasyOCR отключён')
            self.ocr = None

    def _window_starts(self, length):
        last = length - self.WINDOW_SIZE
        if last <= 0:
            return [0]
        step = self.WINDOW_SIZE - self.WINDOW_OVERLAP
        intervals = math.ceil(last / step)
        return [index * last // intervals for index in range(intervals + 1)]

    def _yolo_detect(self, img_bgr):
        with torch.inference_mode():
            results = self.model(img_bgr, conf=self.MIN_CONF, imgsz=self.WINDOW_SIZE, rect=False, verbose=False)
        dets = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                if (x2 - x1) < self.MIN_MARKER_W or (y2 - y1) < self.MIN_MARKER_H:
                    continue
                dets.append({'bbox': (x1, y1, x2, y2), 'conf': float(box.conf[0].cpu().numpy())})
        return dets

    def detect_markers(self, image):
        height, width = image.shape[:2]
        size = self.WINDOW_SIZE
        starts_x = self._window_starts(width)
        all_dets = []
        for y in self._window_starts(height):
            for x in starts_x:
                if self._is_cancelled():
                    return []
                for det in self._yolo_detect(image[y:y + size, x:x + size]):
                    x1, y1, x2, y2 = det['bbox']
                    all_dets.append({'bbox': (x1 + x, y1 + y, x2 + x, y2 + y), 'conf': det['conf']})
        return self._dedup_by_iou(all_dets)

    @staticmethod
    def _iou(b1, b2):
        x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        u = a1 + a2 - inter
        return inter / u if u > 0 else 0

    def _dedup_by_iou(self, dets, iou_thr=0.7):
        if len(dets) < 2:
            return dets
        dets = sorted(dets, key=lambda d: d['conf'], reverse=True)
        keep = []
        for d in dets:
            if not any(self._iou(d['bbox'], k['bbox']) > iou_thr for k in keep):
                keep.append(d)
        return keep

    def filter_top_strip(self, dets, image_height):
        if not dets:
            return []
        upper_limit = image_height * self.TOP_HALF_FRACTION
        candidates = [d for d in dets if (d['bbox'][1] + d['bbox'][3]) / 2 < upper_limit]
        if len(candidates) < 2:
            candidates = dets
        with_y = sorted([(d, (d['bbox'][1] + d['bbox'][3]) / 2) for d in candidates], key=lambda t: t[1])
        threshold = max(20, image_height * self.Y_CLUSTER_THRESHOLD)
        clusters = [[with_y[0]]]
        for item in with_y[1:]:
            if item[1] - clusters[-1][-1][1] > threshold:
                clusters.append([item])
            else:
                clusters[-1].append(item)
        best = max(clusters, key=len)
        return [t[0] for t in best]

    def merge_broken_digits(self, dets):
        if not dets:
            return []
        dets = sorted(dets, key=lambda d: d['bbox'][0])
        groups = [[dets[0]]]
        for d in dets[1:]:
            prev = groups[-1][-1]['bbox']
            gap = d['bbox'][0] - prev[2]
            y_overlap = min(prev[3], d['bbox'][3]) - max(prev[1], d['bbox'][1])
            if gap <= self.X_MERGE_GAP and y_overlap > 0:
                groups[-1].append(d)
            else:
                groups.append([d])
        return groups

    def _ocr_group(self, image, group):
        if self.ocr is None:
            return None
        x1 = min(d['bbox'][0] for d in group); y1 = min(d['bbox'][1] for d in group)
        x2 = max(d['bbox'][2] for d in group); y2 = max(d['bbox'][3] for d in group)
        h, w = image.shape[:2]
        pad = 4
        x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad); y2 = min(h, y2 + pad)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        try:
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if len(crop.shape) == 3 else cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
            results = self.ocr.readtext(crop_rgb, allowlist='0123456789', detail=1, paragraph=False)
            if not results:
                return None
            text = ''.join(c for r in results for c in r[1] if c.isdigit())
            return int(text) if text else None
        except Exception:
            return None

    @staticmethod
    def _detect_value_step(values):
        clean = [v for v in values if v is not None]
        if len(clean) < 3:
            return None
        diffs = [clean[i] - clean[i - 1] for i in range(1, len(clean))]
        diffs = [d for d in diffs if d > 0]
        if not diffs:
            return None
        small = [d for d in diffs if 1 <= d <= 3]
        tens = [d for d in diffs if d >= 10 and d % 10 == 0]
        return 1 if len(small) >= len(tens) else 10

    @staticmethod
    def _assign_grid_indices(xs):
        n = len(xs)
        if n < 2:
            return list(range(n)), None
        gaps = [xs[i + 1] - xs[i] for i in range(n - 1)]
        step = float(np.median(gaps))
        if step <= 0:
            return list(range(n)), None
        indices = [0]
        for g in gaps:
            k = max(1, int(round(g / step)))
            indices.append(indices[-1] + k)
        return indices, step

    def _ransac_line(self, xs, indices, inlier_tol):
        n = len(xs)
        if n < 2:
            return [True] * n
        rng = random.Random(42)
        best_mask, best_inl = None, -1
        for _ in range(self.RANSAC_ITERS):
            i1, i2 = rng.sample(range(n), 2)
            if indices[i2] == indices[i1]:
                continue
            b = (xs[i2] - xs[i1]) / (indices[i2] - indices[i1])
            a = xs[i1] - b * indices[i1]
            mask = [abs(xs[k] - (a + b * indices[k])) <= inlier_tol for k in range(n)]
            cnt = sum(mask)
            if cnt > best_inl:
                best_inl, best_mask = cnt, mask
        return best_mask if best_mask is not None else [True] * n

    def _ransac_value_vs_x(self, markers, step_value, step_px):
        n = len(markers)
        if n < 2 or step_value is None or step_px is None or step_px <= 0:
            return [True] * n
        b_expected = step_value / step_px
        if b_expected <= 0:
            return [True] * n
        rng = random.Random(45)
        best_mask, best_inl = None, -1
        tol = max(1.5, step_value * 0.75)
        for _ in range(self.RANSAC_ITERS):
            i1, i2 = rng.sample(range(n), 2)
            v1, v2 = markers[i1]['value'], markers[i2]['value']
            x1, x2 = markers[i1]['x_center'], markers[i2]['x_center']
            if v1 is None or v2 is None or x2 == x1:
                continue
            b = (v2 - v1) / (x2 - x1)
            if abs(b - b_expected) > 0.5 * b_expected:
                continue
            a = v1 - b * x1
            mask = [(m['value'] is not None and abs(m['value'] - (a + b * m['x_center'])) <= tol) for m in markers]
            cnt = sum(mask)
            if cnt > best_inl:
                best_inl, best_mask = cnt, mask
        return best_mask if best_mask else [True] * n

    def _assign_indices_by_values(self, valid, step_value):
        vals_with_value = [m for m in valid if m['value'] is not None]
        if len(vals_with_value) < 2:
            return valid, []
        residues = Counter(m['value'] % step_value for m in vals_with_value)
        base = residues.most_common(1)[0][0]
        valid_sorted = sorted(valid, key=lambda m: m['x_center'])
        used_indices = set()
        kept, dropped = [], []
        for m in valid_sorted:
            v = m['value']
            if v is None:
                dropped.append((m, 'нет значения')); continue
            if v % step_value != base:
                dropped.append((m, f'остаток {v % step_value} ≠ {base}')); continue
            idx = (v - base) // step_value
            if idx in used_indices:
                dropped.append((m, f'дубликат {idx}')); continue
            used_indices.add(idx)
            m['index'] = idx
            kept.append(m)
        return kept, dropped

    def _recover_zero_marker(self, prefiltered, markers, step_value, step_px):
        if not prefiltered or step_value is None or step_px is None or step_px <= 0:
            return False
        sorted_pref = sorted(prefiltered, key=lambda m: m['x_center'])
        first = sorted_pref[0]
        fv = first['value']
        if fv is None or fv <= 0:
            return False
        steps_to_zero = fv / step_value
        if steps_to_zero <= 0 or steps_to_zero > 20:
            return False
        expected_x = first['x_center'] - steps_to_zero * step_px
        prefiltered_ids = {id(m) for m in prefiltered}
        candidates = [m for m in markers if id(m) not in prefiltered_ids and abs(m['x_center'] - expected_x) < step_px * 0.4]
        if not candidates:
            return False
        candidates.sort(key=lambda m: abs(m['x_center'] - expected_x))
        rec = candidates[0]
        rec['value'] = 0
        rec['recovered'] = True
        prefiltered.append(rec)
        self.log('  🔧 Восстановлена метка 0')
        return True

    def _save_yolo_preview(self, image, all_dets, top_dets, groups, markers, cut_xs, base_name):
        prev = image.copy()
        top_ids = {id(d) for d in top_dets}
        for d in all_dets:
            x1, y1, x2, y2 = d['bbox']
            color = (0, 200, 0) if id(d) in top_ids else (0, 0, 255)
            cv2.rectangle(prev, (x1, y1), (x2, y2), color, 2)
        for g in groups:
            gx1 = min(d['bbox'][0] for d in g); gy1 = min(d['bbox'][1] for d in g)
            gx2 = max(d['bbox'][2] for d in g); gy2 = max(d['bbox'][3] for d in g)
            cv2.rectangle(prev, (gx1 - 2, gy1 - 2), (gx2 + 2, gy2 + 2), (0, 255, 255), 2)
        for m in markers:
            label = str(m['value']) if m['value'] is not None else '?'
            x1, y1, x2, y2 = m['bbox']
            cv2.putText(prev, label, (x1, min(prev.shape[0] - 5, y2 + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        for cx in cut_xs:
            cv2.line(prev, (cx, 0), (cx, prev.shape[0] - 1), (0, 0, 255), 3)
        out_dir = os.path.join(self.output_dir, '_yolo_preview')
        os.makedirs(out_dir, exist_ok=True)
        _imwrite_unicode(os.path.join(out_dir, f'{base_name}_yolo_preview.jpg'), prev)

    def _save_preview(self, image, markers, cut_xs, base_name):
        prev = image.copy()
        for m in markers:
            x1, y1, x2, y2 = m['bbox']
            cv2.rectangle(prev, (x1, y1), (x2, y2), (0, 255, 0), 3)
            label = str(m['value']) if m['value'] is not None else '?'
            cv2.putText(prev, label, (x1, max(24, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        for cx in cut_xs:
            cv2.line(prev, (cx, 0), (cx, prev.shape[0] - 1), (0, 0, 255), 3)
        prev_dir = os.path.join(self.output_dir, '_preview')
        os.makedirs(prev_dir, exist_ok=True)
        _imwrite_unicode(os.path.join(prev_dir, f'{base_name}_preview.jpg'), prev)

    def process_image(self, image_path):
        if self._is_cancelled():
            return
        self.log(f'\n=== {os.path.basename(image_path)} ===')
        image = _imread_unicode(image_path, cv2.IMREAD_COLOR)
        if image is None:
            self.log('  ✗ Не удалось прочитать'); return
        h, w = image.shape[:2]
        self.log(f'  Размер: {w}×{h}')
        name = Path(image_path).name
        base = "".join(c for c in Path(image_path).stem if c.isalnum() or c in (' ', '-', '_')).rstrip() or 'img'
        reference = Path(self.output_dir) / "_meta" / f"{base}_reference.jpg"
        reference.parent.mkdir(parents=True, exist_ok=True)
        scale = min(1, 1800 / w, 240 / h)
        _imwrite_unicode(str(reference), cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                                                   interpolation=cv2.INTER_AREA))
        record = self.cut_records[name] = {
            "panorama": file_identity(image_path), "size": [w, h], "base": base,
            "reference": reference.name, "cuts_px": [], "ranges_mm": [],
            "markers": [], "tiles": [], "warnings": ["Недостаточно надёжных меток для автоматической нарезки."],
            "reviews": [],
        }

        all_dets = self.detect_markers(image)
        if self._is_cancelled():
            return
        if not all_dets:
            self.log('  ✗ Метки не найдены'); return
        top_dets = self.filter_top_strip(all_dets, h)
        if not top_dets:
            self.log('  ✗ После Y-фильтра пусто'); return
        groups = self.merge_broken_digits(top_dets)

        self.load_ocr()
        markers = []
        for g in groups:
            if self._is_cancelled():
                return
            x1 = min(d['bbox'][0] for d in g); y1 = min(d['bbox'][1] for d in g)
            x2 = max(d['bbox'][2] for d in g); y2 = max(d['bbox'][3] for d in g)
            markers.append({'x_center': (x1 + x2) / 2.0, 'bbox': (x1, y1, x2, y2), 'value': self._ocr_group(image, g)})
        markers.sort(key=lambda m: m['x_center'])
        self.log(f'  OCR: {[str(m["value"]) if m["value"] is not None else "?" for m in markers]}')

        step_value = self._detect_value_step([m['value'] for m in markers]) or 1
        if len(markers) < 2:
            self.log('  ⚠ < 2 меток — пропуск'); return

        xs = [m['x_center'] for m in markers]
        indices, step_est = self._assign_grid_indices(xs)
        if step_est is None:
            self.log('  ✗ Не удалось оценить шаг'); return
        inlier_tol = max(2.0, step_est * self.RANSAC_INLIER_TOL_FRAC)
        x_mask = self._ransac_line(xs, indices, inlier_tol)
        val_mask = self._ransac_value_vs_x(markers, step_value, step_est)

        for k, m in enumerate(markers):
            m['index_x'] = indices[k]; m['is_x_inlier'] = bool(x_mask[k]); m['is_val_inlier'] = bool(val_mask[k])

        prefiltered = []
        for m in markers:
            if m['value'] is None:
                if m['is_x_inlier']:
                    prefiltered.append(m)
                continue
            if not m['is_val_inlier']:
                continue
            prefiltered.append(m)

        if len(prefiltered) < 2:
            self.log('  ✗ < 2 меток после фильтра')
            base = "".join(c for c in os.path.splitext(os.path.basename(image_path))[0] if c.isalnum() or c in (' ', '-', '_')).rstrip() or 'img'
            self._save_yolo_preview(image, all_dets, top_dets, groups, markers, [], base)
            return

        self._recover_zero_marker(prefiltered, markers, step_value, step_est)

        has_all_values = all(m['value'] is not None for m in prefiltered)
        if has_all_values:
            kept, _ = self._assign_indices_by_values(prefiltered, step_value)
            valid = sorted(kept, key=lambda m: m['index'])
        else:
            for m in prefiltered:
                m['index'] = m['index_x']
            valid = prefiltered

        if len(valid) < 2:
            self.log('  ✗ < 2 меток после фильтрации 2'); return

        min_idx = min(m['index'] for m in valid)
        if min_idx > 0:
            for m in valid:
                m['index'] -= min_idx

        grouped = {}
        for m in valid:
            grouped.setdefault(m['index'] // self.GROUP_SIZE, []).append(m)
        group_ids = sorted(grouped.keys())

        cut_xs = []
        for i in range(len(group_ids) - 1):
            cur = sorted(grouped[group_ids[i]], key=lambda m: m['x_center'])
            nxt = sorted(grouped[group_ids[i + 1]], key=lambda m: m['x_center'])
            cut_xs.append(int((cur[-1]['bbox'][2] + nxt[0]['bbox'][0]) / 2))

        span_mm = self.GROUP_SIZE * self.MARKER_STEP_MM
        tile_ranges = [(int(gid) * span_mm, (int(gid) + 1) * span_mm) for gid in group_ids]
        self.log(f'  Снимков: {len(group_ids)}, диапазоны мм: {tile_ranges}')

        base = "".join(c for c in os.path.splitext(os.path.basename(image_path))[0] if c.isalnum() or c in (' ', '-', '_')).rstrip() or 'img'
        record.update(
            cuts_px=cut_xs, ranges_mm=tile_ranges,
            markers=[{"x": round(m["x_center"]), "bbox": [int(value) for value in m["bbox"]],
                      "number": None if m["value"] is None else int(m["value"])} for m in valid],
            warnings=marker_warnings(markers, valid),
        )
        record["tiles"] = self._save_tiles(image, cut_xs, base, tile_ranges)
        if len(record["tiles"]) != len(group_ids):
            record["warnings"].append("Не все рассчитанные тайлы записаны. Проверьте границы и файлы.")
        self._save_preview(image, valid, cut_xs, base)
        self._save_yolo_preview(image, all_dets, top_dets, groups, markers, cut_xs, base)

    def _save_tiles(self, image, cut_xs, base_name, tile_ranges=None):
        h, w = image.shape[:2]
        boundaries = [0] + cut_xs + [w]
        saved = []
        for i in range(len(boundaries) - 1):
            if self._is_cancelled():
                raise InterruptedError("Нарезка отменена")
            x1, x2 = boundaries[i], boundaries[i + 1]
            if x2 - x1 < self.MIN_TILE_WIDTH:
                continue
            tile = image[:, x1:x2]
            suffix = ""
            if tile_ranges and i < len(tile_ranges):
                mm_from, mm_to = tile_ranges[i]
                suffix = f"_{mm_from}-{mm_to}"
            path = os.path.join(self.output_dir, f'{base_name}_tile_{i:03d}{suffix}.jpg')
            if tile.ndim == 3:
                tile = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
            if _imwrite_unicode(path, tile):
                saved.append({"file": Path(path).name, "rect_px": [x1, 0, x2, h],
                              "range_mm": tile_ranges[i] if suffix else None})
            else:
                self.log(f'  ⚠ Не удалось записать тайл: {path}')
        self.log(f'  ✓ Сохранено тайлов: {len(saved)}')
        return saved

    def _clean_previous_outputs(self):
        """Удаляет старые тайлы и превью перед новой нарезкой, чтобы не смешивать запуски."""
        exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
        for folder in (
            self.output_dir,
            os.path.join(self.output_dir, '_preview'),
            os.path.join(self.output_dir, '_yolo_preview'),
        ):
            if not os.path.isdir(folder):
                continue
            for fname in os.listdir(folder):
                if fname.lower().endswith(exts):
                    try:
                        os.remove(os.path.join(folder, fname))
                    except Exception:
                        pass

    def run(self, progress_cb=None) -> bool:
        if not os.path.exists(self.input_dir):
            return False
        exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
        images = sorted([f for f in os.listdir(self.input_dir) if f.lower().endswith(exts)])
        if not images:
            return False
        self.load_yolo()
        self.load_ocr()
        self._clean_previous_outputs()
        for i, f in enumerate(images):
            if self._is_cancelled():
                self.log('⏱ Нарезка отменена пользователем')
                return False
            if progress_cb:
                progress_cb(i + 1, len(images))
            try:
                self.process_image(os.path.join(self.input_dir, f))
            except InterruptedError:
                raise
            except Exception as ex:
                self.log(f'  ✗ Ошибка {f}: {ex}')
                if f in self.cut_records:
                    self.cut_records[f]["warnings"].append(f"Ошибка нарезки: {ex}")
            if f not in self.cut_records:
                self.cut_records[f] = {"tiles": [], "reviews": [], "warnings": ["Не удалось прочитать панораму."]}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return not self._is_cancelled()


# ==============================================================================
# ЧАСТЬ 3: ДЕТЕКТОР ДЕФЕКТОВ
# ==============================================================================
class YOLODetector:
    HIGH_CONF = 0.50
    CONTRAST_VALUES = [-0.3, 0.3]
    BRIGHTNESS_VALUES = [0.0]

    def __init__(self, model_path=None, input_dir=None, output_dir=None, log_callback=None):
        self.model_path = model_path or os.path.join(DIR_DEFECT_MODEL, 'best.pt')
        self.input_dir = input_dir or DIR_DEFECT_TILES
        self.output_dir = output_dir or DIR_DETECTION
        self.detection_tiles_folder = os.path.join(DIR_CACHE, 'detection_tiles_cache')
        self.model = None
        self.infer_imgsz = None
        self.max_tile_size = 620
        self.overlap = 50
        self.edge_extension = 10
        self.contrast_values = list(self.CONTRAST_VALUES)
        self.brightness_values = list(self.BRIGHTNESS_VALUES)
        self.edge_ignore_margin = 150
        self.cancel_event = threading.Event()
        self.use_half = torch.cuda.is_available()
        self.log_callback = log_callback

    def _log(self, msg: str):
        if self.log_callback:
            try:
                self.log_callback(msg)
            except Exception:
                pass

    def setup(self):
        candidates = [self.model_path, _find_defect_model()]
        found = None
        for c in candidates:
            if c and os.path.exists(c):
                found = c; break
        if not found:
            return False
        self.model_path = found
        config_path = Path(DIR_DEFECT_MODEL) / 'config.json'
        self.infer_imgsz = _read_defect_imgsz(config_path)
        if self.infer_imgsz is not None:
            self._log(f"  Вход YOLO для дефектов: {self.infer_imgsz} · {config_path.name}")
        try:
            self.model = get_yolo(self.model_path)
        except Exception as ex:
            self._log(f"❌ Не удалось загрузить модель дефектов: {ex}")
            return False
        os.makedirs(self.input_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.detection_tiles_folder, exist_ok=True)
        return True

    def get_tile_position_with_extension(self, tile_idx, total_width, total_height, crop_top=0):
        """Согласованный расчёт позиции 1D-тайла по горизонтальной полосе."""
        step = max(1, self.max_tile_size - self.overlap)
        band_height = min(total_height, self.max_tile_size)
        if total_width <= self.max_tile_size:
            x_start_main = 0
        else:
            x_start_main = min(tile_idx * step, total_width - self.max_tile_size)
        x_start = max(0, x_start_main - self.edge_extension)
        x_end = min(total_width, x_start_main + self.max_tile_size + self.edge_extension)
        return [x_start, crop_top, x_end - x_start, band_height]

    def tile_large_image(self, image_path):
        """Нарезает центральную полосу сварного шва на перекрывающиеся тайлы с точными смещениями."""
        tile_records = []
        try:
            with PILImage.open(image_path) as img:
                orig_width, orig_height = img.size
                crop_top = 0
                band_height = orig_height
                if orig_height > self.max_tile_size:
                    crop_top = (orig_height - self.max_tile_size) // 2
                    img = img.crop((0, crop_top, orig_width, crop_top + self.max_tile_size))
                    band_height = self.max_tile_size
                img_array = np.array(img)

            if len(img_array.shape) == 2:
                img_rgb = np.stack([img_array] * 3, axis=2)
            elif img_array.shape[2] >= 3:
                img_rgb = img_array[:, :, :3]
            else:
                img_rgb = np.repeat(img_array, 3, axis=2)

            if img_rgb.dtype != np.uint8:
                mn, mx = float(img_rgb.min()), float(img_rgb.max())
                if mx > mn:
                    img_rgb = ((img_rgb.astype(np.float32) - mn) / (mx - mn) * 255.0).astype(np.uint8)
                else:
                    img_rgb = np.zeros_like(img_rgb, dtype=np.uint8)

            step = max(1, self.max_tile_size - self.overlap)
            if orig_width <= self.max_tile_size:
                cols = 1
            else:
                cols = max(1, math.ceil((orig_width - self.overlap) / step))

            base_name = "".join(
                c for c in os.path.splitext(os.path.basename(image_path))[0]
                if c.isalnum() or c in (' ', '-', '_')
            ).rstrip() or "img"
            sub = os.path.join(self.detection_tiles_folder, base_name)
            os.makedirs(sub, exist_ok=True)

            seen_starts = set()
            for col in range(cols):
                if orig_width <= self.max_tile_size:
                    x_start_main = 0
                else:
                    x_start_main = min(col * step, orig_width - self.max_tile_size)
                if x_start_main in seen_starts:
                    continue
                seen_starts.add(x_start_main)

                x_start = max(0, x_start_main - self.edge_extension)
                x_end = min(orig_width, x_start_main + self.max_tile_size + self.edge_extension)
                tile = img_rgb[0:band_height, x_start:x_end]
                tile_path = os.path.join(sub, f"detect_tile_{col:04d}_x{x_start_main}.jpg")
                if not _imwrite_unicode(tile_path, cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)):
                    self._log(f"    ⚠ Не удалось сохранить временный тайл: {tile_path}")
                    continue
                tile_records.append({
                    'path': tile_path,
                    'x_offset': int(x_start),
                    'y_offset': int(crop_top),
                    'tile_width': int(x_end - x_start),
                    'tile_height': int(band_height),
                    'original_width': int(orig_width),
                    'original_height': int(orig_height),
                    'crop_top': int(crop_top),
                    'band_height': int(band_height),
                })
            return tile_records, orig_width, orig_height
        except Exception as ex:
            self._log(f"    ✗ Ошибка тайлинга {os.path.basename(image_path)}: {ex}")
            return [], 0, 0

    def ensure_min_size(self, image, min_size=320):
        """Масштабирует слишком маленький тайл до min_size и возвращает коэффициенты масштаба."""
        h, w = image.shape[:2]
        if h > 0 and w > 0 and (h < min_size or w < min_size):
            scale = max(min_size / h, min_size / w)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            return resized, (new_w / float(w)), (new_h / float(h))
        return image, 1.0, 1.0

    def apply_image_adjustments(self, image, contrast, brightness):
        img_float = image.astype(np.float32) / 255.0
        adjusted = (img_float - 0.5) * (1 + contrast) + 0.5 + brightness
        return (np.clip(adjusted, 0, 1) * 255).astype(np.uint8)

    def filter_edge_detections(self, detections, band_height, crop_top=0):
        """Отфильтровывает ложные срабатывания у верхнего и нижнего краёв активной полосы."""
        if band_height <= self.edge_ignore_margin * 2 + 40:
            return detections
        y_min_ok = crop_top + self.edge_ignore_margin
        y_max_ok = crop_top + band_height - self.edge_ignore_margin
        return [d for d in detections if d['bbox'][1] >= y_min_ok and d['bbox'][3] <= y_max_ok]

    def apply_nms(self, detections, iou_threshold=0.5):
        if not detections:
            return []
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        keep = []
        while detections:
            best = detections.pop(0)
            keep.append(best)
            to_remove = []
            for i, det in enumerate(detections):
                x1 = max(best['bbox'][0], det['bbox'][0]); y1 = max(best['bbox'][1], det['bbox'][1])
                x2 = min(best['bbox'][2], det['bbox'][2]); y2 = min(best['bbox'][3], det['bbox'][3])
                inter = max(0, x2 - x1) * max(0, y2 - y1)
                a1 = (best['bbox'][2] - best['bbox'][0]) * (best['bbox'][3] - best['bbox'][1])
                a2 = (det['bbox'][2] - det['bbox'][0]) * (det['bbox'][3] - det['bbox'][1])
                union = a1 + a2 - inter
                if union > 0 and inter / union > iou_threshold:
                    to_remove.append(i)
            for i in sorted(to_remove, reverse=True):
                detections.pop(i)
        return keep

    def _predict(self, imgs):
        use_default_size = self.infer_imgsz is None
        size = self.model.overrides.get('imgsz', DEFAULT_CFG.imgsz) if use_default_size else self.infer_imgsz
        options = dict(conf=0.25, iou=0.5, imgsz=size, rect=use_default_size, verbose=False)
        with torch.inference_mode():
            try:
                return self.model(imgs, half=self.use_half, **options)
            except Exception:
                if self.use_half:
                    self.use_half = False
                    return self.model(imgs, half=False, **options)
                raise

    def _extract_boxes(self, result_obj, original_info, scale_x=1.0, scale_y=1.0, contrast=0.0, brightness=0.0):
        dets = []
        if result_obj.boxes is None:
            return dets
        for box in result_obj.boxes:
            rx1, ry1, rx2, ry2 = box.xyxy[0].cpu().numpy()
            x1 = int(round(rx1 / scale_x))
            y1 = int(round(ry1 / scale_y))
            x2 = int(round(rx2 / scale_x))
            y2 = int(round(ry2 / scale_y))
            if original_info:
                ox = x1 + original_info['x_offset']
                oy = y1 + original_info['y_offset']
                ox2 = x2 + original_info['x_offset']
                oy2 = y2 + original_info['y_offset']
            else:
                ox, oy, ox2, oy2 = x1, y1, x2, y2
            cls_id = int(box.cls[0].cpu().numpy())
            dets.append({
                'bbox': [int(ox), int(oy), int(ox2), int(oy2)],
                'bbox_tile': [int(x1), int(y1), int(x2), int(y2)],
                'confidence': float(box.conf[0].cpu().numpy()),
                'class_id': cls_id,
                'class_name': self.model.names.get(cls_id, 'defect'),
                'contrast': float(contrast),
                'brightness': float(brightness),
            })
        return dets

    def _run_model(self, img_bgr, original_info, contrast, brightness, scale_x=1.0, scale_y=1.0):
        results = self._predict(img_bgr)
        dets = []
        for r in results:
            dets.extend(self._extract_boxes(r, original_info, scale_x, scale_y, contrast, brightness))
        return dets

    def _run_model_batch(self, imgs_bgr, original_infos, scales):
        results = self._predict(imgs_bgr)
        all_dets = []
        for r, info, (sx, sy) in zip(results, original_infos, scales):
            all_dets.append(self._extract_boxes(r, info, sx, sy, 0.0, 0.0))
        return all_dets

    def process_single_tile(self, tile_path, original_info):
        try:
            img = _imread_unicode(tile_path, cv2.IMREAD_COLOR)
            if img is None:
                return None, [], None
            orig_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            orig_h_tile, orig_w_tile = orig_rgb.shape[:2]
            scaled_rgb, sx, sy = self.ensure_min_size(orig_rgb, 320)

            base_dets = self._run_model(
                cv2.cvtColor(scaled_rgb, cv2.COLOR_RGB2BGR), original_info, 0.0, 0.0, sx, sy
            )
            base_max = max((d['confidence'] for d in base_dets), default=0.0)

            if base_max >= self.HIGH_CONF:
                best_dets = base_dets
                best_c, best_b = 0.0, 0.0
            else:
                best_dets = base_dets
                best_conf = base_max
                best_c, best_b = 0.0, 0.0
                for c in self.contrast_values:
                    for b in self.brightness_values:
                        if self.cancel_event.is_set():
                            return None, [], None
                        if c == 0.0 and b == 0.0:
                            continue
                        adj = self.apply_image_adjustments(scaled_rgb, c, b)
                        dets = self._run_model(
                            cv2.cvtColor(adj, cv2.COLOR_RGB2BGR), original_info, c, b, sx, sy
                        )
                        cur = max((d['confidence'] for d in dets), default=0.0)
                        if cur > best_conf:
                            best_conf, best_dets, best_c, best_b = cur, dets, c, b

            band_h = original_info.get('band_height', orig_h_tile) if original_info else orig_h_tile
            crop_top = original_info.get('crop_top', 0) if original_info else 0
            best_dets = self.filter_edge_detections(best_dets, band_h, crop_top=crop_top)

            result = orig_rgb.copy()
            for det in best_dets:
                x1, y1, x2, y2 = det['bbox_tile']; conf = det['confidence']
                color = (0, 0, 255) if conf < 0.25 else (0, 165, 255) if conf < 0.5 else (0, 255, 0)
                cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
                cv2.putText(result, f"{conf:.2f}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            return cv2.cvtColor(result, cv2.COLOR_RGB2BGR), best_dets, {
                'width': orig_w_tile, 'height': orig_h_tile,
                'best_contrast': best_c, 'best_brightness': best_b,
                'best_confidence': max((d['confidence'] for d in best_dets), default=0.0),
            }
        except Exception as ex:
            self._log(f"    ✗ Ошибка обработки тайла {os.path.basename(tile_path)}: {ex}")
            return None, [], None

    def _cleanup_tiles(self, tile_records, subfolder):
        for rec in tile_records:
            tp = rec['path'] if isinstance(rec, dict) else rec
            try:
                os.remove(tp)
            except Exception:
                pass
        try:
            os.rmdir(subfolder)
        except Exception:
            pass

    def process_large_image(self, image_path, log_cb=None, progress_cb=None):
        tile_records, width, height = self.tile_large_image(image_path)
        if not tile_records:
            return None, [], None
        subfolder = os.path.dirname(tile_records[0]['path'])

        all_dets = []
        use_batch = self.use_half and len(tile_records) > 1
        batch_size = 8 if use_batch else 1

        try:
            for start in range(0, len(tile_records), batch_size):
                if self.cancel_event.is_set():
                    break
                batch_recs = tile_records[start:start + batch_size]

                imgs, valid_recs, scales = [], [], []
                for rec in batch_recs:
                    img = _imread_unicode(rec['path'], cv2.IMREAD_COLOR)
                    if img is None:
                        continue
                    img_rgb, sx, sy = self.ensure_min_size(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), 320)
                    imgs.append(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
                    valid_recs.append(rec)
                    scales.append((sx, sy))

                if use_batch and len(imgs) > 1:
                    batch_dets_list = self._run_model_batch(imgs, valid_recs, scales)
                    for rec, dets in zip(valid_recs, batch_dets_list):
                        if self.cancel_event.is_set():
                            break
                        max_conf = max((d['confidence'] for d in dets), default=0.0)
                        if max_conf < self.HIGH_CONF:
                            _, extra_dets, _ = self.process_single_tile(rec['path'], rec)
                            dets = extra_dets
                        else:
                            dets = self.filter_edge_detections(
                                dets, rec['band_height'], crop_top=rec['crop_top']
                            )
                        all_dets.extend(dets)
                else:
                    for rec in valid_recs:
                        if self.cancel_event.is_set():
                            break
                        _, dets, _ = self.process_single_tile(rec['path'], rec)
                        all_dets.extend(dets)

                if progress_cb:
                    progress_cb(min(start + batch_size, len(tile_records)), len(tile_records))

            if self.cancel_event.is_set():
                return None, [], None

            if all_dets:
                all_dets = self.apply_nms(all_dets, iou_threshold=0.5)

            result = self.create_visualization(image_path, width, height, all_dets)
            return result, all_dets, {
                'width': width, 'height': height, 'is_tiled': True, 'tile_count': len(tile_records)
            }
        finally:
            self._cleanup_tiles(tile_records, subfolder)

    def create_visualization(self, original_path, width, height, detections):
        try:
            original = _imread_unicode(original_path, cv2.IMREAD_COLOR)
            if original is None:
                original = np.zeros((height, width, 3), dtype=np.uint8)
            for det in detections:
                x1, y1, x2, y2 = det['bbox']; conf = det['confidence']
                color = (0, 0, 255) if conf < 0.25 else (0, 165, 255) if conf < 0.5 else (0, 255, 0)
                cv2.rectangle(original, (x1, y1), (x2, y2), color, 2)
                cv2.putText(original, f"{conf:.2f}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            return original
        except Exception as ex:
            self._log(f"    ✗ Ошибка визуализации: {ex}")
            return np.zeros((height, width, 3), dtype=np.uint8)

    def process_image(self, image_path, progress_cb=None):
        try:
            img = _imread_unicode(image_path, cv2.IMREAD_COLOR)
            if img is None:
                self._log(f"    ✗ Не удалось прочитать файл: {image_path}")
                return None, None, None
            height, width = img.shape[:2]
            if width > self.max_tile_size * 1.5 or height > self.max_tile_size * 1.5:
                return self.process_large_image(image_path, progress_cb=progress_cb)
            result, dets, info = self.process_single_tile(image_path, None)
            if info:
                info['width'] = width; info['height'] = height
            return result, dets, info
        except Exception as ex:
            self._log(f"    ✗ Ошибка анализа {os.path.basename(image_path)}: {ex}")
            return None, None, None

    def run(self, log_callback=None, progress_callback=None):
        if log_callback is not None:
            self.log_callback = log_callback
        if not self.setup():
            self._log(f"❌ Модель не найдена: {self.model_path}")
            return False
        if not os.path.exists(self.input_dir):
            return False
        exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
        image_files = sorted([f for f in os.listdir(self.input_dir) if f.lower().endswith(exts)])
        if not image_files:
            return False

        total_dets = 0
        n = len(image_files)
        cancelled = False
        for i, filename in enumerate(image_files):
            if self.cancel_event.is_set():
                cancelled = True
                self._log("⏱ Отменено пользователем")
                break
            input_path = os.path.join(self.input_dir, filename)
            output_path = os.path.join(self.output_dir, filename)
            self._log(f"[{i + 1}/{n}] {filename}...")

            def tile_progress(cur, tot):
                if tot > 1:
                    self._log(f"    тайл {cur}/{tot}")

            result_image, detections, image_info = self.process_image(input_path, progress_cb=tile_progress)
            if self.cancel_event.is_set():
                cancelled = True
                self._log("⏱ Отменено пользователем")
                break
            if result_image is not None and image_info is not None:
                if not _imwrite_unicode(output_path, result_image):
                    self._log(f"    ⚠ Не удалось сохранить результат: {output_path}")
                json_path = os.path.splitext(output_path)[0] + '.json'
                with open(json_path, 'w', encoding='utf-8') as f:
                    json.dump({
                        'image': filename, 'image_size': [image_info['width'], image_info['height']],
                        'is_tiled': image_info.get('is_tiled', False),
                        'detections_count': len(detections), 'detections': detections,
                    }, f, indent=2, ensure_ascii=False)
                total_dets += len(detections)
                self._log(f"    ✓ {len(detections)} дефектов")
            if progress_callback:
                progress_callback(i + 1, n)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if not cancelled:
            self._log(f"\n✅ Готово. Всего дефектов: {total_dets}")
        return not cancelled


# ==============================================================================
# ЧАСТЬ 4: ФОНОВЫЕ ПОТОКИ QT (QTHREAD) ДЛЯ НАРЕЗКИ И ДЕТЕКЦИИ
# ==============================================================================
class JobWorker(QThread):
    log_signal = Signal(str)
    progress_signal = Signal(int, int, str)

    def __init__(self, operation, cancel_event):
        super().__init__()
        self.operation = operation
        self.cancel_event = cancel_event
        self.result = None
        self.error = None
        self.cancelled = False

    def run(self):
        try:
            self.result = self.operation(self.progress_signal.emit, self.log_signal.emit, self.cancel_event)
        except InterruptedError:
            self.cancelled = True
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class TilerWorker(JobWorker):
    def __init__(self, model_path, input_dir, output_dir, cancel_event):
        def operation(progress, log, cancel):
            target = Path(output_dir)
            with TemporaryDirectory(prefix='.cut-', dir=target.parent) as tmp:
                staged = Path(tmp) / 'files'
                tiler = DigitBasedTiler(
                    model_path=model_path, input_dir=input_dir, output_dir=str(staged),
                    log_callback=log, cancel_event=cancel,
                )
                done = tiler.run(lambda cur, total: progress(cur, total, f"Панорама {cur}/{total}"))
                check_cancelled(cancel)
                count = _image_count(staged)
                if not done or not count and (not tiler.cut_records or _image_count(target)):
                    raise ValueError("Тайлы не созданы. Проверьте ориентацию снимка и читаемость меток мерного пояса.")
                write_record(staged / CUT_FILE, {
                    "schema": 1, "revision": uuid4().hex, "created_utc": utc_now(), "weights": file_identity(model_path),
                    "panoramas": tiler.cut_records,
                })
                publish_directory(staged, target)
            return count

        super().__init__(operation, cancel_event)


class DetectorWorker(JobWorker):
    def __init__(self, model_path, input_dir, output_dir, cancel_event):
        def operation(progress, log, cancel):
            target = Path(output_dir)
            expected = image_paths(input_dir)
            with TemporaryDirectory(prefix='.detect-', dir=target.parent) as tmp:
                staged = Path(tmp) / 'files'
                detector = YOLODetector(model_path=model_path, input_dir=input_dir, output_dir=str(staged),
                                        log_callback=log)
                detector.cancel_event = cancel
                done = detector.run(progress_callback=lambda cur, total: progress(cur, total, f"Тайл {cur}/{total}"))
                check_cancelled(cancel)
                if not done:
                    raise ValueError("Поиск дефектов не запущен. Проверьте веса модели и журнал.")
                confirmed = image_paths(staged)
                if not expected or [path.name for path in expected] != [path.name for path in confirmed]:
                    raise ValueError("Поиск дефектов не сформировал результат для каждого тайла. Подробности в журнале.")
                count = sum(len(read_detections(path.with_suffix('.json'))[1]) for path in confirmed)
                write_record(staged / DETECTION_FILE, {
                    "schema": 1, "created_utc": utc_now(), "weights": file_identity(model_path),
                    "tiles": [file_identity(path) for path in expected], "marks": count,
                    "cut_revision": read_record(Path(input_dir) / CUT_FILE).get("revision"),
                })
                if (target / REVIEW_FILE).is_file():
                    history = target.parent / "_cache" / "review_history"
                    old_review = target / REVIEW_FILE
                    write_record(history / f"{review_key(old_review)}.json", read_record(old_review))
                publish_directory(staged, target)
            return count

        super().__init__(operation, cancel_event)


# ==============================================================================
# ЧАСТЬ 5: ВИДЖЕТ 16-БИТНОЙ ГИСТОГРАММЫ И ХОЛСТ С ПОДДЕРЖКОЙ ROI И ДЕНСИТОМЕТРА
# ==============================================================================
class HistogramWidget(QWidget):
    """
    Виджет гистограммы 16-битного снимка (как в Дисофт64 / DISOFT 3.0.5)
    с поддержкой логарифмической шкалы и маркерами уровней чёрного и белого.
    Двойной щелчок по гистограмме вызывает автоподстройку уровней.
    """
    double_clicked_signal = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(86)
        self.setMaximumHeight(100)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Распределение яркости текущего изображения. В декодере двойной щелчок включает автоуровни.")
        self.bins = None
        self.log_scale = True
        self.black_pct = 0.0
        self.white_pct = 100.0
        self.min_val = 0
        self.max_val = 65535
        self._raw_hist = None
        self._hist_cache_key = None
        self.theme = 'dark'

    def set_theme(self, theme):
        self.theme = theme
        self.update()

    def _rebuild_bins(self):
        """Пересчитывает нормированные столбцы гистограммы из кэша сырых бинов."""
        if self._raw_hist is None:
            self.bins = None
            return
        if self.log_scale:
            hist_f = np.log1p(self._raw_hist.astype(np.float32))
        else:
            hist_f = self._raw_hist.astype(np.float32)
        mx_h = float(hist_f.max())
        self.bins = (hist_f / mx_h) if mx_h > 0 else np.zeros(128, dtype=np.float32)

    def update_markers(self, black_pct: float, white_pct: float, log_scale: bool):
        """Мгновенное обновление линий уровней и шкалы без пересчёта np.histogram."""
        scale_changed = (self.log_scale != log_scale)
        self.black_pct = black_pct
        self.white_pct = white_pct
        self.log_scale = log_scale
        if scale_changed and self._raw_hist is not None:
            self._rebuild_bins()
        self.update()

    def set_histogram_data(
        self,
        arr: np.ndarray | None,
        invert: bool,
        black_pct: float,
        white_pct: float,
        log_scale: bool,
        cache_key=None,
    ):
        self.black_pct = black_pct
        self.white_pct = white_pct
        scale_changed = (self.log_scale != log_scale)
        self.log_scale = log_scale

        if arr is None or arr.size == 0:
            self.bins = None
            self._raw_hist = None
            self._hist_cache_key = None
            self.update()
            return

        full_key = (cache_key, invert) if cache_key is not None else None
        if full_key is not None and full_key == self._hist_cache_key and self._raw_hist is not None:
            if scale_changed:
                self._rebuild_bins()
            self.update()
            return

        values = DicomDecoderCore.measurement_plane(arr, invert=invert)
        raw_min = float(values.min())
        raw_max = float(values.max())
        self.min_val, self.max_val = round(raw_min), round(raw_max)
        if raw_max > raw_min:
            self._raw_hist, _ = np.histogram(values, bins=128, range=(raw_min, raw_max))
        else:
            self._raw_hist = np.zeros(128, dtype=np.int64)
            self._raw_hist[0] = values.size

        self._hist_cache_key = full_key
        self._rebuild_bins()
        self.update()

    def mouseDoubleClickEvent(self, event):
        self.double_clicked_signal.emit()
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect()

        # Фон
        palette = PALETTES[self.theme]
        painter.fillRect(rect, QColor(palette['plot']))
        painter.setPen(QColor(palette['border']))
        painter.drawRect(rect.adjusted(0, 0, -1, -1))

        w = rect.width()
        h = rect.height()

        if self.bins is None or len(self.bins) == 0:
            painter.setPen(QColor(palette["muted"]))
            painter.setFont(self.font())
            painter.drawText(rect, Qt.AlignCenter, "Нет данных гистограммы")
            return

        # Затенение отсечённых областей слева и справа
        bx = 1 + round((self.black_pct / 100.0) * (w - 3))
        wx = 1 + round((self.white_pct / 100.0) * (w - 3))

        painter.setClipRect(rect.adjusted(1, 1, -1, -1))
        if bx > 0:
            painter.fillRect(QRect(1, 1, bx, h - 2), QColor(palette["clipped_area"]))
        if wx < w:
            painter.fillRect(QRect(wx, 1, w - wx - 1, h - 2), QColor(palette["clipped_area"]))

        # Отрисовка кривой гистограммы
        n = len(self.bins)
        step_x = w / float(n)
        poly = QPolygonF()
        poly.append(QPoint(0, h - 2))
        for i, val in enumerate(self.bins):
            px = i * step_x
            py = (h - 4) - val * (h - 12)
            poly.append(QPoint(int(px), int(py)))
        poly.append(QPoint(w, h - 2))

        painter.setPen(QPen(QColor(palette["plot_line"]), 1.2))
        painter.setBrush(QBrush(QColor(palette["plot_fill"])))
        painter.drawPolygon(poly)

        # Нижняя и верхняя границы окна яркости
        painter.setPen(QPen(QColor(palette["level_low"]), 2))
        painter.drawLine(bx, 1, bx, h - 2)

        painter.setPen(QPen(QColor(palette["level_high"]), 2))
        painter.drawLine(wx, 1, wx, h - 2)


class PanoramaViewport(QGraphicsView):
    """
    Аппаратный холст с поддержкой:
    - вписывания по высоте/ширине, 1:1 и плавного зума (Ctrl + Колесо)
    - перетаскивания мышью (ScrollHandDrag)
    - выделения области интереса (ROI) для максимального контраста («Волшебная палочка» DISOFT)
    - живого денситометра (передача координат пикселя под курсором для расчёта GL и SNR)
    """
    cursor_pixel_signal = Signal(int, int)
    roi_selected_signal = Signal(int, int, int, int)
    detail_requested = Signal()
    zoom_changed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene_obj = QGraphicsScene(self)
        self.setScene(self.scene_obj)

        self.pixmap_item = QGraphicsPixmapItem()
        # Включаем аппаратное сглаживание для самого элемента изображения
        self.pixmap_item.setTransformationMode(Qt.SmoothTransformation)
        self.scene_obj.addItem(self.pixmap_item)

        self.zoom_mode = 'fit_height'
        self._preset = 'fit_height'
        self._applying_zoom = False
        self._extra_tiles = []
        self.native_detail = False
        self.has_image = False

        # Режим выделения области интереса (ROI)
        self.roi_mode = False
        self.roi_origin = QPoint()
        self.rubber_band = QRubberBand(QRubberBand.Rectangle, self.viewport())

        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self._highlight_rect_item = None
        self.set_theme('dark')
        self._focus_animation = QVariantAnimation(self)
        self._focus_animation.setStartValue(0.0)
        self._focus_animation.setEndValue(1.0)
        self._focus_animation.setDuration(280)
        self._focus_animation.setEasingCurve(QEasingCurve.InOutCubic)
        self._focus_animation.valueChanged.connect(self._animate_focus)
        self.setFrameShape(QFrame.NoFrame)

    def set_theme(self, theme):
        self.theme = theme
        self.setBackgroundBrush(QColor(PALETTES[theme]['viewport_canvas']))
        if self._highlight_rect_item is not None:
            self._style_defect_highlight()
        self.viewport().update()

    def _style_defect_highlight(self):
        palette = PALETTES[self.theme]
        pen = QPen(QColor(palette["defect_line"]), 2)
        pen.setCosmetic(True)
        self._highlight_rect_item.setPen(pen)
        self._highlight_rect_item.setBrush(QBrush(QColor(palette["defect_fill"])))

    def clear_defect_highlight(self):
        """Удаляет рамку выделенного дефекта со сцены."""
        self._focus_animation.stop()
        if self._highlight_rect_item is not None:
            if self._highlight_rect_item.scene() == self.scene_obj:
                self.scene_obj.removeItem(self._highlight_rect_item)
            self._highlight_rect_item = None

    def highlight_defect_box(self, x1: int, y1: int, x2: int, y2: int):
        """Подсвечивает дефект контрастной рамкой и центрирует вьюпорт."""
        self.clear_defect_highlight()
        if not self.has_image:
            return
        rect = QRectF(x1, y1, max(1, x2 - x1), max(1, y2 - y1))
        self._highlight_rect_item = self.scene_obj.addRect(rect)
        self._style_defect_highlight()
        self._highlight_rect_item.setZValue(100)
        self._ensure_detail()
        self.zoom_mode = 'custom'
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._focus_start = self.mapToScene(self.viewport().rect().center())
        self._focus_end = rect.center()
        self._focus_start_scale = self.transform().m11()
        self._focus_end_scale = min(12.0, max(0.01, min(
            self.viewport().width() / (rect.width() + 76),
            self.viewport().height() / (rect.height() + 76),
        )))
        self._focus_animation.start()

    def _animate_focus(self, progress):
        scale = self._focus_start_scale + (self._focus_end_scale - self._focus_start_scale) * progress
        center = self._focus_start + (self._focus_end - self._focus_start) * progress
        anchor = self.transformationAnchor()
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        self.setTransform(QTransform.fromScale(scale, scale))
        self.centerOn(center)
        self.setTransformationAnchor(anchor)
        self._update_smoothing_by_zoom()

    def _update_smoothing_by_zoom(self):
        """Включает сглаживание на общем плане и показывает чёткие пиксели при увеличении > 200%."""
        current_scale = self.transform().m11()
        self.zoom_changed.emit(current_scale)
        self.setRenderHint(QPainter.SmoothPixmapTransform, current_scale <= 2.0)
        if current_scale > 2.0:
            self.pixmap_item.setTransformationMode(Qt.FastTransformation)
        else:
            self.pixmap_item.setTransformationMode(Qt.SmoothTransformation)

        for tile in self._extra_tiles:
            tile.setTransformationMode(self.pixmap_item.transformationMode())

    def _ensure_detail(self):
        if self.has_image and not self.native_detail:
            self.native_detail = True
            if self.pixmap_item.transform().m11() != 1.0 or self.pixmap_item.transform().m22() != 1.0:
                self.detail_requested.emit()

    def set_roi_mode(self, enabled: bool):
        self.roi_mode = enabled
        if enabled:
            self.setDragMode(QGraphicsView.NoDrag)
            self.viewport().setCursor(Qt.CrossCursor)
        else:
            self.rubber_band.hide()
            self.setDragMode(QGraphicsView.ScrollHandDrag)

    def set_image_from_numpy(self, arr: np.ndarray, preserve_view=False, source_size=None):
        if arr is None:
            self.clear_image()
            return
        h, w = arr.shape[:2]
        size = source_size or QSize(w, h)
        previous_center = self.mapToScene(self.viewport().rect().center())
        same_view = preserve_view and self.has_image and self.sceneRect().size() == size
        if not same_view:
            self.clear_defect_highlight()
            self.zoom_mode = self._preset
        for item in self._extra_tiles:
            self.scene_obj.removeItem(item)
        self._extra_tiles.clear()

        # Keep individual pixmaps below native backend texture / drawable limits.
        transform = QTransform.fromScale(size.width() / w, size.height() / h)
        for y in range(0, h, 8192):
            for x in range(0, w, 8192):
                block = arr[y:y + 8192, x:x + 8192]
                if arr.ndim == 2:
                    pixels = np.ascontiguousarray(block, dtype=np.uint8)
                    fmt = QImage.Format_Grayscale8
                else:
                    pixels = cv2.cvtColor(block, cv2.COLOR_BGR2RGB)
                    fmt = QImage.Format_RGB888
                bh, bw = pixels.shape[:2]
                image = QImage(pixels.data, bw, bh, pixels.strides[0], fmt)
                pixmap = QPixmap.fromImage(image.copy())
                if x or y:
                    item = self.scene_obj.addPixmap(pixmap)
                    self._extra_tiles.append(item)
                else:
                    item = self.pixmap_item
                    item.setPixmap(pixmap)
                item.setTransform(transform)
                item.setPos(x * transform.m11(), y * transform.m22())
                item.show()
        self.scene_obj.setSceneRect(0, 0, size.width(), size.height())
        self.has_image = True
        if same_view:
            self.centerOn(previous_center)
            self._update_smoothing_by_zoom()
        else:
            self.apply_zoom()

    def clear_image(self):
        self.clear_defect_highlight()
        for item in self._extra_tiles:
            self.scene_obj.removeItem(item)
        self._extra_tiles.clear()
        self.has_image = False
        self.zoom_mode = self._preset
        self.native_detail = self._preset == '1:1'
        self.pixmap_item.setPixmap(QPixmap())
        self.scene_obj.setSceneRect(QRectF())
        self.zoom_changed.emit(0.0)
        self.viewport().update()

    def set_zoom_mode(self, mode: str):
        if mode not in ('fit_both', 'fit_height', 'fit_width', '1:1'):
            return
        self._focus_animation.stop()
        self._preset = self.zoom_mode = mode
        if mode == '1:1':
            self._ensure_detail()
            self.native_detail = True
        else:
            self.native_detail = False
        self.apply_zoom()

    def apply_zoom(self):
        rect = self.sceneRect()
        if self._applying_zoom or not self.has_image or rect.isEmpty() or self.zoom_mode == 'custom':
            return
        self._applying_zoom = True
        anchor = self.transformationAnchor()
        try:
            self.setTransformationAnchor(QGraphicsView.NoAnchor)
            # Select bars from the unobstructed viewport first, avoiding feedback at a fit boundary.
            self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            available = self.maximumViewportSize()
            aspect_difference = rect.width() * available.height() - rect.height() * available.width()
            if self.zoom_mode == 'fit_height' and aspect_difference > 0:
                self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
            elif self.zoom_mode == 'fit_width' and aspect_difference < 0:
                self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
            elif self.zoom_mode == '1:1':
                self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
                self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            size = self.maximumViewportSize()
            sx, sy = size.width() / rect.width(), size.height() / rect.height()
            scale = {'fit_both': min(sx, sy), 'fit_height': sy, 'fit_width': sx, '1:1': 1.0}[self.zoom_mode]
            self.setTransform(QTransform.fromScale(scale, scale))
            self.centerOn(rect.center())
        finally:
            self.setTransformationAnchor(anchor)
            self._applying_zoom = False
        self._update_smoothing_by_zoom()

    def resizeEvent(self, event):
        center = self.mapToScene(self.viewport().rect().center()) if self.has_image else None
        super().resizeEvent(event)
        if self.has_image and self.zoom_mode in ('fit_height', 'fit_width', 'fit_both'):
            self.apply_zoom()
        if center is not None:
            self.centerOn(center)

    def mousePressEvent(self, event):
        self._focus_animation.stop()
        if self.roi_mode and self.has_image and event.button() == Qt.LeftButton:
            self.roi_origin = event.position().toPoint()
            self.rubber_band.setGeometry(QRect(self.roi_origin, QSize()))
            self.rubber_band.show()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos_pt = event.position().toPoint()
        if self.roi_mode and self.rubber_band.isVisible():
            self.rubber_band.setGeometry(QRect(self.roi_origin, pos_pt).normalized())
            event.accept()
            return

        if self.has_image:
            scene_pt = self.mapToScene(pos_pt)
            ix, iy = int(scene_pt.x()), int(scene_pt.y())
            pix = self.sceneRect()
            if 0 <= ix < pix.width() and 0 <= iy < pix.height():
                self.cursor_pixel_signal.emit(ix, iy)
            else:
                self.cursor_pixel_signal.emit(-1, -1)

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.roi_mode and self.rubber_band.isVisible() and event.button() == Qt.LeftButton:
            rect_vp = self.rubber_band.geometry()
            self.rubber_band.hide()
            if rect_vp.width() > 6 and rect_vp.height() > 6:
                tl = self.mapToScene(rect_vp.topLeft())
                br = self.mapToScene(rect_vp.bottomRight())
                pix = self.sceneRect().toRect()
                x1 = max(0, min(pix.width() - 1, int(min(tl.x(), br.x()))))
                y1 = max(0, min(pix.height() - 1, int(min(tl.y(), br.y()))))
                x2 = max(0, min(pix.width(), int(max(tl.x(), br.x()))))
                y2 = max(0, min(pix.height(), int(max(tl.y(), br.y()))))
                if x2 - x1 > 4 and y2 - y1 > 4:
                    self.roi_selected_signal.emit(x1, y1, x2, y2)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if not self.has_image:
            return
        self._focus_animation.stop()
        if event.modifiers() & Qt.ControlModifier:
            self._ensure_detail()
            self.zoom_mode = 'custom'
            self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
            factor = 1.18 if event.angleDelta().y() > 0 else (1.0 / 1.18)
            old_scale = self.transform().m11()
            new_scale = min(32.0, max(min(0.005, old_scale), old_scale * factor))
            self.scale(new_scale / old_scale, new_scale / old_scale)
            self._update_smoothing_by_zoom()
            event.accept()
            return
        else:
            if self.zoom_mode == 'fit_height' and self.horizontalScrollBar().maximum() > 0:
                delta = event.angleDelta().y() or event.angleDelta().x()
                self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta)
                event.accept()
            else:
                super().wheelEvent(event)

    def drawBackground(self, painter: QPainter, rect: QRectF):
        super().drawBackground(painter, rect)
        if not self.has_image:
            painter.save()
            painter.resetTransform()
            vr = self.viewport().rect()
            painter.setPen(QColor(PALETTES[self.theme]['viewport_text']))
            f1 = self.font()
            f1.setPointSize(14)
            f1.setWeight(QFont.Bold)
            painter.setFont(f1)
            painter.drawText(vr.adjusted(0, -15, 0, -15), Qt.AlignCenter, "НЕТ ИЗОБРАЖЕНИЯ")
            painter.setFont(self.font())
            painter.drawText(vr.adjusted(0, 22, 0, 22), Qt.AlignCenter, "Добавить снимки · Ctrl+O")
            painter.restore()


# ==============================================================================
# ЧАСТЬ 6: ДИАЛОГОВЫЕ ОКНА (СТАРТОВЫЙ ЭКРАН И СПРАВКА)
# ==============================================================================
class WelcomeDialog(QDialog):
    """Session selection and quick access to the file chooser."""

    def __init__(self, sessions_list: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("WorkerEXP · Рабочие сессии")
        self.resize(720, 440)
        self.selected_session = None
        self.open_file = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(10)
        title = QLabel("WorkerEXP")
        title.setObjectName("lbl_welcome_title")
        layout.addWidget(title)
        subtitle = QLabel("Цифровая радиография сварных швов")
        subtitle.setObjectName("lbl_welcome_sub")
        layout.addWidget(subtitle)
        self.models_status = QLabel(
            f"Модель меток: {'доступна' if _find_digit_model() else 'отсутствует'}   ·   "
            f"Модель дефектов: {'доступна' if _find_defect_model() else 'отсутствует'}"
        )
        self.models_status.setObjectName("lbl_models_status")
        layout.addWidget(self.models_status)

        caption = QLabel("Недавние сессии")
        caption.setObjectName("lbl_section_header")
        layout.addWidget(caption)
        self.table = QTableWidget(len(sessions_list), 4)
        self.table.setHorizontalHeaderLabels(["Создана", "Исходный файл / ID", "Файлы", "Этап"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        for row, name in enumerate(sessions_list):
            folder = Path(APP_WORKSPACE_DIR) / name
            try:
                date = datetime.strptime(name, "session_%Y%m%d_%H%M%S").strftime("%d.%m.%Y  %H:%M:%S")
            except ValueError:
                date = "—"
            try:
                state = json.loads((folder / '_cache/autosave.json').read_text(encoding='utf-8'))
                source = state.get('current_file_name') or name
            except (OSError, ValueError, AttributeError):
                source = name
            groups = ['05_defect_panoramas', '06_defect_tiles', '09_detection_results']
            counts = [_image_count(folder / group) for group in groups]
            stage = "Декодер"
            for count, label in zip(counts, ("Панорамы", "Тайлы", "Результаты")):
                if count:
                    stage = label
            if (folder / '09_detection_results/protocol.html').is_file() or any((folder / 'Протоколы').glob('protocol_*.docx')):
                stage = "Протокол"
            for column, value in enumerate((date, source, str(sum(counts)), stage)):
                item = QTableWidgetItem(value)
                item.setData(Qt.UserRole, name)
                item.setToolTip(name)
                self.table.setItem(row, column, item)
        self.table.cellDoubleClicked.connect(self.on_row_activated)
        layout.addWidget(self.table, 1)

        buttons = QHBoxLayout()
        btn_new = QPushButton("Новая сессия")
        btn_new.clicked.connect(self.accept_new)
        buttons.addWidget(btn_new)
        btn_open = QPushButton("Открыть файлы…")
        btn_open.setObjectName("btn_primary")
        style_icon(btn_open, "open", primary=True)
        btn_open.clicked.connect(self.accept_file)
        buttons.addWidget(btn_open)
        buttons.addStretch(1)
        btn_load = QPushButton("Продолжить сессию")
        btn_load.setEnabled(bool(sessions_list))
        btn_load.clicked.connect(self.on_load_clicked)
        buttons.addWidget(btn_load)
        layout.addLayout(buttons)
        if sessions_list:
            self.table.selectRow(0)
        update_icons(self, getattr(parent, 'theme', 'dark'))

    def accept_new(self):
        self.selected_session = None
        self.accept()

    def accept_file(self):
        self.open_file = True
        self.accept_new()

    def on_row_activated(self, row: int, _col: int):
        item = self.table.item(row, 0)
        if item:
            self.selected_session = item.data(Qt.UserRole)
            self.accept()

    def on_load_clicked(self):
        self.on_row_activated(self.table.currentRow(), 0)


class HelpDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Руководство оператора · WorkerEXP")
        self.resize(820, 500)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        sections = (
            ("1. Старт", "Быстрый старт", """
                <ol><li>Нажмите <b>Ctrl+O</b> или «Добавить снимки» в панели «Сессия».
                Для выбора нескольких файлов используйте Ctrl, для диапазона — Shift.
                Переключайте снимки в списке исходных файлов, а кадры — стрелками вверху.</li>
                <li>Проверьте, что маркировка читается слева направо.
                При необходимости поверните или отразите снимок.</li>
                <li>Чтобы добавить снимки из всей папки, выберите «Файл → Открыть папку».
                Настройте уровни и нажмите <b>Сохранить кадр</b> (Ctrl+S). Все кадры файла сохраняются по Ctrl+Shift+S.
                Текущие параметры применяются ко всем кадрам открытого файла.</li>
                <li>В меню «Обработка» запустите нарезку, затем детекцию. Результаты доступны через «Сессия».</li></ol>"""),
            ("2. Коррекция", "Редактирование снимка · инструменты просмотра Дисофт 64", """
                <p>Оригинал хранится в исходной разрядности. Повороты выполняются перед отражениями.
                Медианный фильтр 3×3 подавляет одиночные выбросы. Опция инверсии меняет полярность
                уже декодированного изображения.</p>
                <p><b>Гистограмма</b> под снимком показывает распределение яркости кадра после медианного фильтра
                и инверсии. Авто Ч и Авто Б устанавливают нижний и верхний пороги по процентилям
                0,5 и 99,5. Авто Ч+Б или двойной щелчок по графику меняет оба порога.</p>
                <p>Гамма и CLAHE меняют тонопередачу, F1 и F2 усиливают детали.
                Дополнительные инструменты открывает кнопка «Фильтры». Палитра LUT и цветовая подсветка отсечённых значений действуют только на холсте.
                В разделах с сохранёнными изображениями гистограмма показывает яркость файла на диске.</p>
                <p><b>Денситометр.</b> Под курсором видны координаты и GL до оконного преобразования.
                Локальный SNR равен среднему значению, делённому на стандартное отклонение
                в окне высотой 20 и шириной 55 пикселей. Маленький кадр ограничивает размер окна.
                Нормализованный SNRN требует отдельной калиброванной процедуры.</p>"""),
            ("3. Анализ", "Нарезка и поиск дефектов", """
                <p>На этапе нарезки модель находит метки, OCR считывает числа, а RANSAC проверяет
                их последовательность. Сверьте линии разреза и подписи диапазонов с мерным поясом.</p>
                <p>Детекция обрабатывает сохранённые тайлы. В разделе <b>Результаты</b> выберите файл,
                затем строку таблицы дефектов. Холст покажет область отметки и её границы.
                Уверенность относится к прогнозу модели. Оценку участка выполняет оператор.</p>
                <p>Кнопка остановки отправляет запрос отмены. Приложение дождётся завершения текущего шага.</p>"""),
            ("4. Навигация", "Масштаб, ROI и горячие клавиши", """
                <ul><li><b>Ctrl+0 / Пробел</b> — весь снимок по центру.</li><li><b>1 / 2</b> — по высоте / по ширине.</li>
                <li><b>3</b> — 100%, одна единица холста на пиксель оригинала.</li>
                <li><b>Ctrl + колесо</b> — свободный масштаб. Перетаскивание перемещает снимок.</li>
                <li><b>I</b> — инверсия. Повороты ±90° и отражения доступны на панели.</li></ul>
                <p>Для локального контраста включите <b>ROI</b> и обведите участок.
                Чёрный и белый уровни будут рассчитаны по выбранным пикселям и применены ко всему кадру.
                <b>Esc</b> отменяет выделение.</p>"""),
            ("5. Протокол", "Протокол и экспорт", """
                <p>После детекции нажмите <b>Протокол</b>. Редактируемый протокол Word включает страницы ВИК и РК. Таблица РК заполняется из результатов сессии,
                а реквизиты, подписи и итоговое заключение вводит специалист.</p><p><b>Экспорт</b> копирует панорамы, тайлы и результаты,
                включая готовый протокол, в выбранный каталог. Для продолжения работы позднее
                выберите сохранение сессии при выходе.</p>"""),
        )
        for label, title, body in sections:
            page = QTextBrowser()
            page.document().setDocumentMargin(16)
            page.setHtml(f"<h2>{title}</h2>{body}")
            self.tabs.addTab(page, label)
        close = QPushButton("Закрыть")
        close.clicked.connect(self.accept)
        layout.addWidget(close, alignment=Qt.AlignRight)


# ==============================================================================
# ЧАСТЬ 7: ГЛАВНОЕ ОКНО ПРИЛОЖЕНИЯ (PYSIDE6 QMAINWINDOW)
# ==============================================================================
class WorkerExpMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("WorkerEXP — Дефектоскопия и анализ цифровых рентгенограмм")
        self.resize(1560, 940)
        self.setMinimumSize(1200, 740)

        # Состояние данных
        self.raw_frames: list[np.ndarray] = []
        self.preview_cache: dict[int, np.ndarray] = {}
        self._measurement_cache = None
        self._preview_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workerexp-preview")
        QApplication.instance().aboutToQuit.connect(self._shutdown_preview)
        self._preview_future = None
        self._preview_display = None
        self._preview_poll = QTimer(self)
        self._preview_poll.setInterval(12)
        self._preview_poll.timeout.connect(self._poll_preview)
        self.current_file_path: str | None = None
        self.current_file_name: str | None = None
        self._input_files = {}
        self._decoder_index = 0

        self.selected_source = 'decoder'
        self.selected_index = 0
        self._view_positions = {}
        self._source_selections = {}
        self._displayed_view = None
        self.current_detections: list[dict] = []

        # Параметры радиографической коррекции (Дисофт64 / DISOFT 3.0.5)
        self.invert = True
        self.use_clahe = True
        self.flip_h = False
        self.flip_v = False
        self.rotation_deg = 0
        self.gamma_pct = 100
        self.clip_limit = 3.0

        # Уровни гистограммы и фильтрация
        self.black_pct = 0.0
        self.white_pct = 100.0
        self.hist_log_scale = True
        self.highlight_black = False
        self.highlight_white = False
        self.dead_pixel_filter = False
        self.detail_filter_mode = 0  # 0 = Выкл, 1 = Фильтр 1 (Мягкий), 2 = Фильтр 2 (Контуры)
        self.lut_mode = 0            # 0 = Ч/Б, 1 = Сепия, 2 = Jet, 3 = Turbo, 4 = Inferno

        self.panoramas_dirty = False
        self.is_restoring = False
        self._default_frame_settings = self._frame_settings()

        # Фоновые потоки
        self.active_worker: QThread | None = None
        self.cancel_event = threading.Event()

        # Таймеры сглаживания (debounce) для плавной работы ползунков и записи автосейва
        self._render_debounce_timer = QTimer(self)
        self._render_debounce_timer.setSingleShot(True)
        self._render_debounce_timer.setInterval(40)
        self._render_debounce_timer.timeout.connect(self._request_preview)

        self._autosave_debounce_timer = QTimer(self)
        self._autosave_debounce_timer.setSingleShot(True)
        self._autosave_debounce_timer.setInterval(600)
        self._autosave_debounce_timer.timeout.connect(self.save_session_state)

        self.settings = QSettings(str(Path(APP_WORKSPACE_DIR) / 'preferences.ini'), QSettings.IniFormat)
        self.theme = self.settings.value('theme', 'dark')
        if self.theme not in PALETTES:
            self.theme = 'dark'
        self._busy_stage = None
        self._cut_outdated = False
        self._detection_outdated = False
        self._report_totals_key = None
        self._report_total = None
        self._close_after_worker = False
        self._exported_for_close = False
        self._build_menu_and_toolbar()
        self._build_central_workspace()
        self._build_statusbar()
        self.frame_prev.setEnabled(False)
        self.frame_next.setEnabled(False)
        self.frame_caption.setText("— / —")
        self._build_shortcuts()
        self._apply_theme(self.theme)
        self._update_controls_lock()
        self._update_source_counts()

        # Автосохранение каждые 60 секунд
        self.autosave_timer = QTimer(self)
        self.autosave_timer.timeout.connect(self.save_session_state)
        self.autosave_timer.start(60000)

        # Стартовый экран выбора сессии
        QTimer.singleShot(50, self._show_welcome_screen)

    def _apply_theme(self, theme):
        self.theme = theme
        app = QApplication.instance()
        app.setPalette(native_palette(theme))
        app.setStyleSheet(stylesheet(theme, configure_typography(app)))
        self.viewport.set_theme(theme)
        self.hist_widget.set_theme(theme)
        self.log_highlighter.theme = theme
        self.log_highlighter.rehighlight()
        update_icons(self, theme)
        self.settings.setValue('theme', theme)

    def _build_shortcuts(self):
        actions = (
            ('Space', lambda: self.viewport.set_zoom_mode('fit_both')),
            ('1', lambda: self.viewport.set_zoom_mode('fit_height')),
            ('2', lambda: self.viewport.set_zoom_mode('fit_width')),
            ('3', lambda: self.viewport.set_zoom_mode('1:1')),
            ('I', self._toggle_invert),
            ('Ctrl+0', lambda: self.viewport.set_zoom_mode('fit_both')),
            ('Esc', lambda: self.btn_roi_mode.setChecked(False)),
            ('F8', self._next_mark),
        )
        for key, callback in actions:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(callback)

    def _build_statusbar(self):
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)

        self.lbl_status_levels = QLabel("Уровни —")
        self.lbl_status_levels.setObjectName("lbl_status_levels")
        self.status_bar.addWidget(self.lbl_status_levels)

        self.lbl_status_cursor = QLabel("Курсор: —  |  GL (Уровень серого): —  |  SNR (20×55 ISO 17635-2): —")
        self.lbl_status_cursor.setObjectName("lbl_status_cursor")
        self.status_bar.addWidget(self.lbl_status_cursor, stretch=1)
        self.lbl_zoom = QLabel("Масштаб —")
        self.lbl_zoom.setProperty("monospace", True)
        self.status_bar.addPermanentWidget(self.lbl_zoom)
        self.viewport.zoom_changed.connect(self._update_zoom_label)

    def _update_zoom_label(self, scale):
        self.zoom_button.setText(f"{scale:.0%}" if scale else "Масштаб")
        self.lbl_zoom.setText(
            f"Масштаб {scale:.0%} · {'Пиксели' if scale > 2.0 else 'Сглаживание'}" if scale else "Масштаб —"
        )

    # --------------------------------------------------------------------------
    # Верхнее меню и панель инструментов
    # --------------------------------------------------------------------------
    def _build_menu_and_toolbar(self):
        menubar = self.menuBar()

        # Меню: Файл
        file_menu = menubar.addMenu("Файл")
        self.action_open = act_open = QAction("Открыть файлы…", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self.action_open_file)
        file_menu.addAction(act_open)

        self.action_folder = file_menu.addAction("Открыть папку…", self.action_open_folder)
        self.action_save = file_menu.addAction("Сохранить текущий кадр", self.save_current_frame)
        self.action_save.setShortcut("Ctrl+S")
        self.action_save_all = file_menu.addAction("Сохранить все кадры файла", lambda: self.save_to_workspace())
        self.action_save_all.setShortcut("Ctrl+Shift+S")

        file_menu.addSeparator()
        self.action_export = act_export = QAction("Экспортировать все этапы на ПК...", self)
        act_export.triggered.connect(self.export_all_to_local_pc)
        file_menu.addAction(act_export)
        self.action_protocol = file_menu.addAction("Сформировать протокол (Word)", self.start_protocol)

        file_menu.addSeparator()
        self.action_digit_weights = act_import_digit = QAction("Импорт весов модели цифр (.pt)...", self)
        act_import_digit.triggered.connect(self.action_import_digit_model)
        file_menu.addAction(act_import_digit)

        self.action_defect_weights = act_import_defect = QAction("Импорт весов модели дефектов (.pt)...", self)
        act_import_defect.triggered.connect(self.action_import_defect_model)
        file_menu.addAction(act_import_defect)

        file_menu.addSeparator()
        act_exit = QAction("Выход из программы...", self)
        act_exit.setShortcut("Ctrl+Q")
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

        folders = menubar.addMenu("Рабочие папки")
        folders.addAction("Панорамы (05)", lambda: open_system_folder(DIR_DEFECT_PANORAMAS))
        folders.addAction("Тайлы (06)", lambda: open_system_folder(DIR_DEFECT_TILES))
        folders.addAction("Результаты (09)", lambda: open_system_folder(DIR_DETECTION))
        folders.addSeparator()
        folders.addAction("Папка сессии", lambda: open_system_folder(CURRENT_SESSION_DIR))

        # Меню: Экран
        view_menu = menubar.addMenu("Экран")
        view_menu.addAction("Показать целиком", lambda: self.viewport.set_zoom_mode('fit_both'))
        view_menu.addAction("Вписать по высоте", lambda: self.viewport.set_zoom_mode('fit_height'))
        view_menu.addAction("Вписать по ширине", lambda: self.viewport.set_zoom_mode('fit_width'))
        view_menu.addAction("Масштаб 1:1 (Пиксель в пиксель)", lambda: self.viewport.set_zoom_mode('1:1'))

        # Меню: Отображения и Уровни (Дисофт64)
        disp_menu = menubar.addMenu("Отображения")
        disp_menu.addAction("Инвертировать (Негатив / Позитив)", self._toggle_invert)
        disp_menu.addSeparator()
        disp_menu.addAction("Автоматическое определение уровня чёрного", lambda: self.auto_adjust_levels('black'))
        disp_menu.addAction("Автоматическое определение уровня белого", lambda: self.auto_adjust_levels('white'))
        disp_menu.addAction("Автоматическое определение обоих уровней", lambda: self.auto_adjust_levels('both'))
        disp_menu.addSeparator()
        disp_menu.addAction("Отразить по горизонтали (↔)", self._toggle_flip_h)
        disp_menu.addAction("Отразить по вертикали (↕)", self._toggle_flip_v)
        disp_menu.addAction("Повернуть на 90° по часовой (↻)", self._rotate_90_cw)
        disp_menu.addAction("Повернуть на 90° против часовой (↺)", self._rotate_90_ccw)
        disp_menu.addSeparator()
        disp_menu.addAction("Показать исходный кадр без коррекции", self.show_raw_unfiltered)
        disp_menu.addAction("Сбросить фильтры к стандартным", self.reset_filters)

        # Меню: Дефектоскопия
        ndt_menu = menubar.addMenu("Дефектоскопия")
        self.btn_cut = ndt_menu.addAction("Выполнить нарезку панорам по меткам", self.start_cutting)
        self.action_review_cuts = ndt_menu.addAction("Проверить границы нарезки…", lambda: self._review_cuts())
        self.btn_detect = ndt_menu.addAction("Запустить поиск дефектов", self.start_detection)
        ndt_menu.addSeparator()

        # Меню: Справка
        help_act = QAction("Справка", self)
        help_act.triggered.connect(lambda: HelpDialog(self).exec())
        menubar.addAction(help_act)

        self.menu_corner = QWidget(menubar)
        corner_layout = QHBoxLayout(self.menu_corner)
        corner_layout.setContentsMargins(0, 0, 8, 0)
        self.lbl_models_status = QLabel("")
        self.lbl_models_status.setObjectName("lbl_models_status")
        corner_layout.addWidget(self.lbl_models_status)
        self.theme_select = ThemeComboBox()
        self.theme_select.setAccessibleName("Тема оформления")
        self.theme_select.addItem("Тёмная", 'dark')
        self.theme_select.addItem("Светлая", 'light')
        self.theme_select.setCurrentIndex(self.theme_select.findData(self.theme))
        self.theme_select.currentIndexChanged.connect(
            lambda index: self._apply_theme(self.theme_select.itemData(index))
        )
        corner_layout.addWidget(self.theme_select)
        menubar.setCornerWidget(self.menu_corner, Qt.TopRightCorner)
        self.update_models_status_label()

        toolbar = QToolBar("Рабочие инструменты")
        toolbar.setMovable(False)
        self.addToolBar(Qt.TopToolBarArea, toolbar)

        def button(text, name, icon, callback, tooltip=None):
            widget = QPushButton(text)
            widget.setObjectName(name)
            widget.setCursor(Qt.PointingHandCursor)
            if icon:
                style_icon(widget, icon, name in {"btn_primary", "btn_detect"})
            widget.setToolTip(tooltip or text)
            widget.setAccessibleName(tooltip or text)
            if callback is not None:
                widget.clicked.connect(callback)
            toolbar.addWidget(widget)
            return widget

        brand = QLabel("WorkerEXP")
        brand.setObjectName("station_brand")
        toolbar.addWidget(brand)
        self.btn_open = button("", "btn_flat", "open", self.action_open_file, "Добавить снимки в сессию · Ctrl+O")
        self.drawer_toggle = button("Сессия", "btn_flat", None, None, "Кадры, этапы и результаты сессии")
        self.drawer_toggle.setCheckable(True)
        toolbar.addSeparator()
        self.file_caption = QLabel("Снимок не открыт")
        self.file_caption.setObjectName("file_caption")
        self.file_caption.setFixedWidth(225)
        toolbar.addWidget(self.file_caption)
        self.frame_prev = button("‹", "frame_arrow", None, lambda: self._step_frame(-1), "Предыдущий кадр")
        self.frame_caption = QLabel()
        self.frame_caption.setAlignment(Qt.AlignCenter)
        self.frame_caption.setMinimumWidth(70)
        toolbar.addWidget(self.frame_caption)
        self.frame_next = button("›", "frame_arrow", None, lambda: self._step_frame(1), "Следующий кадр")
        toolbar.addSeparator()
        zoom = button("Масштаб", "btn_flat", None, None)
        zoom.setMenu(view_menu)
        self.zoom_button = zoom
        self.filters_toggle = button("Фильтры", "btn_flat", "levels", None, "Тонопередача, фильтры и геометрия")
        self.filters_toggle.setCheckable(True)
        toolbar.addSeparator()
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        toolbar.addWidget(spacer)
        processing = button("Обработка", "btn_flat", "cut", None)
        processing.setMenu(ndt_menu)
        ndt_menu.addAction(self.action_protocol)
        ndt_menu.addAction(self.action_export)
        self.btn_stop = button("Стоп", "btn_stop", "stop", self.stop_task)
        self.stop_toolbar_action = toolbar.actions()[-1]
        self.stop_toolbar_action.setVisible(False)
        self.btn_save = button("Сохранить кадр", "btn_primary", "save",
                               self.save_current_frame, "Сохранить текущий кадр · Ctrl+S")

    def _step_frame(self, delta):
        row = self.selected_index + delta
        if 0 <= row < self.image_table.rowCount():
            self.image_table.selectRow(row)
            self._on_table_row_clicked(row, 0)

    def _build_stepper(self):
        stepper = QFrame()
        stepper.setObjectName("stepper")
        row = QVBoxLayout(stepper)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(7)
        self.step_buttons = {}
        for stage, name, source in (
            ('prepare', '1  Кадры', 'decoder'),
            ('cut', '2  Нарезка', 'tiles'),
            ('detect', '3  Детекция', 'results'),
            ('report', '4  Протокол', None),
        ):
            button = QPushButton(name)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            if source:
                button.clicked.connect(lambda checked=False, key=source: self._navigate_source(key))
            else:
                button.clicked.connect(self.open_protocol)
            self.step_buttons[stage] = (button, name)
            row.addWidget(button)
        return stepper

    def _navigate_source(self, key):
        for index in range(self.source_select.count()):
            if self.source_select.itemData(index) == key:
                if index == self.source_select.currentIndex():
                    self._on_source_combo_changed(index)
                else:
                    self.source_select.setCurrentIndex(index)
                return

    # --------------------------------------------------------------------------
    # Построение 3-панельной рабочей области
    # --------------------------------------------------------------------------
    def _build_central_workspace(self):
        main_splitter = QSplitter(Qt.Horizontal, self)
        main_splitter.setChildrenCollapsible(False)
        workspace = QWidget()
        workspace.setObjectName("workspace")
        layout = QVBoxLayout(workspace)
        layout.setSpacing(6)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(main_splitter, 1)
        self.setCentralWidget(workspace)

        # ======================================================================
        # 1. ЛЕВАЯ ПАНЕЛЬ: ОБЪЕКТЫ СЕССИИ И ДЕФЕКТЫ
        # ======================================================================
        left_panel = QWidget()
        left_panel.setObjectName("left_panel")
        left_panel.setMinimumWidth(205)
        left_panel.setMaximumWidth(460)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(8)

        lbl_obj = QLabel("Объекты сессии")
        lbl_obj.setObjectName("lbl_section_header")
        left_layout.addWidget(lbl_obj)
        left_layout.addWidget(self._build_stepper())

        self.source_select = ThemeComboBox()
        self.source_items = [
            ('decoder', '1. Декодер · 16 бит'),
            ('panoramas', '2. Панорамы'),
            ('preview', '3. Контроль нарезки'),
            ('yolo_preview', '4. Детекции меток'),
            ('tiles', '5. Тайлы'),
            ('results', '6. Результаты'),
        ]
        for key, title in self.source_items:
            self.source_select.addItem(title, userData=key)
        self.source_select.currentIndexChanged.connect(self._on_source_combo_changed)
        left_layout.addWidget(self.source_select)
        self.input_select = ThemeComboBox()
        self.input_select.setAccessibleName("Исходный файл")
        self.input_select.currentIndexChanged.connect(self._select_input_file)
        left_layout.addWidget(self.input_select)
        self._refresh_input_list()

        self.btn_add_inputs = QPushButton("Добавить снимки…")
        self.btn_add_inputs.setObjectName("btn_flat")
        self.btn_add_inputs.setCursor(Qt.PointingHandCursor)
        self.btn_add_inputs.setToolTip("Выберите один или несколько файлов для добавления в сессию")
        self.btn_add_inputs.clicked.connect(self.action_open_file)
        left_layout.addWidget(self.btn_add_inputs)

        row_btns = QHBoxLayout()
        btn_refresh = QPushButton("Обновить")
        style_icon(btn_refresh, "refresh")
        btn_refresh.setObjectName("btn_flat")
        btn_refresh.setCursor(Qt.PointingHandCursor)
        btn_refresh.clicked.connect(self.refresh_file_list)

        btn_folder = QPushButton("Каталог")
        style_icon(btn_folder, "open")
        btn_folder.setObjectName("btn_flat")
        btn_folder.setCursor(Qt.PointingHandCursor)
        btn_folder.clicked.connect(lambda: open_system_folder(self._get_source_folder() or DIR_DEFECT_PANORAMAS))

        row_btns.addWidget(btn_refresh)
        row_btns.addWidget(btn_folder)
        left_layout.addLayout(row_btns)

        self.image_table = QTableWidget(0, 2)
        self.image_table.setHorizontalHeaderLabels(["Файл", "Разрешение"])
        self.image_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.image_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.image_table.setIconSize(QSize(50, 25))
        self.image_table.verticalHeader().setVisible(False)
        self.image_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.image_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.image_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.image_table.setAlternatingRowColors(True)
        self.image_table.cellClicked.connect(self._on_table_row_clicked)
        left_layout.addWidget(self.image_table, stretch=3)

        # Секция списка дефектов (активна при выборе результатов детекции)
        self.defect_panel = QWidget()
        defect_layout = QVBoxLayout(self.defect_panel)
        defect_layout.setContentsMargins(0, 4, 0, 0)
        defect_layout.setSpacing(4)

        self.lbl_defects_title = QLabel("ДЕФЕКТЫ СНИМКА (0)")
        self.lbl_defects_title.setObjectName("lbl_section_header")
        review_bar = QHBoxLayout()
        review_bar.addWidget(self.lbl_defects_title, 1)
        self.review_button = QPushButton("Решение…")
        self.review_button.setToolTip("Изменить статус и комментарий выбранной отметки")
        self.review_button.clicked.connect(self._edit_mark_review)
        self.review_button.setEnabled(False)
        review_bar.addWidget(self.review_button)
        self.next_mark_button = QPushButton("Следующая отметка")
        self.next_mark_button.clicked.connect(self._next_mark)
        review_bar.addWidget(self.next_mark_button)
        defect_layout.addLayout(review_bar)

        self.defect_table = QTableWidget(0, 6)
        self.defect_table.setMinimumHeight(82)
        self.defect_table.setHorizontalHeaderLabels(["№", "Класс дефекта", "Уверенность, %", "X, Y", "Ш × В, пкс", "Статус"])
        self.defect_table.horizontalHeaderItem(3).setToolTip("Координаты X, Y в исходных пикселях тайла")
        self.defect_table.horizontalHeaderItem(4).setToolTip("Ширина и высота области дефекта в пикселях")
        header = self.defect_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        self.defect_table.verticalHeader().setVisible(False)
        self.defect_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.defect_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.defect_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.defect_table.setAlternatingRowColors(True)
        self.defect_table.cellClicked.connect(self._on_defect_row_clicked)
        self.defect_table.cellDoubleClicked.connect(lambda *_: self._edit_mark_review())
        self.defect_table.currentCellChanged.connect(lambda *_: self._update_review_buttons())
        defect_layout.addWidget(self.defect_table)

        self.defect_panel.setVisible(False)

        rail = QFrame()
        rail.setObjectName("tool_rail")
        tools = QVBoxLayout(rail)
        tools.setContentsMargins(5, 9, 5, 9)
        tools.setSpacing(6)
        for name, tip, callback in (
            ("hand", "Перемещение снимка", lambda: self.btn_roi_mode.setChecked(False)),
            ("roi", "Выделить область для контраста · Esc", None),
            ("invert", "Инверсия · I", self._toggle_invert),
            ("ccw", "Поворот −90°", self._rotate_90_ccw),
            ("cw", "Поворот +90°", self._rotate_90_cw),
            ("search", "Показать целиком · Ctrl+0", lambda: self.viewport.set_zoom_mode('fit_both')),
        ):
            tool = QPushButton()
            style_icon(tool, name)
            tool.setFixedSize(34, 34)
            tool.setAccessibleName(tip)
            tool.setToolTip(tip)
            if callback:
                tool.clicked.connect(callback)
            else:
                self.btn_roi_mode = tool
                tool.setCheckable(True)
                tool.toggled.connect(self._on_roi_button_toggled)
            if name == "hand":
                self.hand_tool = tool
                tool.setCheckable(True)
                tool.setChecked(True)
                tool.clicked.connect(lambda: self.hand_tool.setChecked(True))
            tools.addWidget(tool)
        tools.addStretch()
        rail.setFixedWidth(44)
        main_splitter.addWidget(rail)
        main_splitter.addWidget(left_panel)
        self.drawer_toggle.toggled.connect(left_panel.setVisible)
        left_panel.hide()

        # ======================================================================
        # 2. ЦЕНТРАЛЬНАЯ ПАНЕЛЬ: ХОЛСТ + ЖУРНАЛ ОПЕРАЦИЙ
        # ======================================================================
        center_splitter = QSplitter(Qt.Vertical)
        center_splitter.setChildrenCollapsible(False)

        viewport_container = QWidget()
        viewport_container.setObjectName("viewport_container")
        viewport_container.setMinimumWidth(555)
        viewport_container.setMinimumHeight(260)
        vp_layout = QVBoxLayout(viewport_container)
        vp_layout.setContentsMargins(0, 0, 0, 0)
        vp_layout.setSpacing(0)

        header_bar = QFrame()
        header_bar.setObjectName("header_bar")
        hb_layout = QVBoxLayout(header_bar)
        hb_layout.setSpacing(2)
        hb_layout.setContentsMargins(12, 6, 12, 6)

        self.viewport_title = QLabel("Снимок")
        self.viewport_title.setObjectName("lbl_viewport_title")
        self.viewport_meta = QLabel()
        self.viewport_meta.setObjectName("lbl_viewport_meta")
        self.viewport_meta.setWordWrap(True)
        self.viewport_meta.hide()
        self.viewport_title.setWordWrap(True)

        hb_layout.addWidget(self.viewport_title)
        hb_layout.addWidget(self.viewport_meta)
        left_layout.addWidget(header_bar)

        self.viewport = PanoramaViewport()
        self.viewport.zoom_changed.connect(lambda _: self._autosave_debounce_timer.start())
        for bar in (self.viewport.horizontalScrollBar(), self.viewport.verticalScrollBar()):
            bar.valueChanged.connect(lambda _: self._autosave_debounce_timer.start())
        self.viewport.detail_requested.connect(lambda: self.render_viewport(preserve_view=True))
        self.viewport.cursor_pixel_signal.connect(self._on_cursor_moved_over_image)
        self.viewport.roi_selected_signal.connect(self._on_roi_box_selected)
        vp_layout.addWidget(self.viewport, stretch=1)
        center_splitter.addWidget(viewport_container)

        self.log_container = log_container = QWidget()
        log_container.setObjectName("log_container")
        log_layout = QVBoxLayout(log_container)
        log_layout.setContentsMargins(10, 8, 10, 10)
        log_layout.setSpacing(6)

        log_top_row = QHBoxLayout()
        self.btn_log_toggle = QPushButton("Журнал операций")
        self.btn_log_toggle.setCheckable(True)
        self.btn_log_toggle.setChecked(True)
        style_icon(self.btn_log_toggle, "chevron")
        log_top_row.addWidget(self.btn_log_toggle)
        log_top_row.addStretch(1)

        self.progress_lbl = QLabel("")
        self.progress_lbl.setObjectName("lbl_progress")
        self.progress_lbl.setVisible(False)
        log_top_row.addWidget(self.progress_lbl)

        btn_clear_log = QPushButton("Очистить журнал")
        btn_clear_log.setObjectName("btn_mini")
        btn_clear_log.setCursor(Qt.PointingHandCursor)
        btn_clear_log.clicked.connect(lambda: self.log_box.clear())
        log_top_row.addWidget(btn_clear_log)
        log_layout.addLayout(log_top_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        log_layout.addWidget(self.progress_bar)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(72)
        self.log_box.setMaximumBlockCount(500)
        self.log_box.appendPlainText("Ожидание выбора сессии")
        self.log_highlighter = LogHighlighter(self.log_box.document(), self.theme)
        log_layout.addWidget(self.log_box, stretch=1)

        center_splitter.addWidget(self.defect_panel)
        center_splitter.addWidget(log_container)
        self.defect_panel.hide()
        center_splitter.setSizes([510, 140, 180])
        for index, stretch in enumerate((5, 2, 2)):
            center_splitter.setStretchFactor(index, stretch)
        self.btn_log_toggle.setToolTip("Свернуть или развернуть журнал операций")
        expanded_height = 180
        expanded_limit = log_container.maximumHeight()

        def toggle_log(visible):
            nonlocal expanded_height
            top, defects, journal = center_splitter.sizes()
            if not visible:
                expanded_height = journal
            self.log_box.setVisible(visible)
            btn_clear_log.setVisible(visible)
            log_container.setMaximumHeight(expanded_limit if visible else log_layout.sizeHint().height())
            wanted = expanded_height if visible else log_container.maximumHeight()
            center_splitter.setSizes([max(0, top + journal - wanted), defects, wanted])

        self.btn_log_toggle.toggled.connect(toggle_log)
        self.btn_log_toggle.setChecked(False)
        main_splitter.addWidget(center_splitter)

        # ======================================================================
        # 3. ПРАВАЯ ПАНЕЛЬ: ИНСТРУМЕНТЫ ТОНОПЕРЕДАЧИ ДИСОФТ64 (СО STICKY-КНОПКОЙ)
        # ======================================================================
        right_container = QWidget()
        right_container.setObjectName("right_panel")
        right_container.setMinimumWidth(365)
        right_container.setMaximumWidth(450)
        right_container_layout = QVBoxLayout(right_container)
        right_container_layout.setContentsMargins(0, 0, 0, 8)
        right_container_layout.setSpacing(6)

        right_scroll = QScrollArea()
        right_scroll.setObjectName("right_scroll")
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        right_scroll.setFrameShape(QFrame.NoFrame)

        right_panel = QWidget()
        right_panel.setObjectName("right_panel")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(12, 10, 12, 10)
        right_layout.setSpacing(8)

        # Шапка правой панели
        corr_header = QHBoxLayout()
        lbl_corr = QLabel("Коррекция")
        lbl_corr.setObjectName("lbl_panel_title")
        corr_header.addWidget(lbl_corr)
        corr_header.addStretch(1)

        self.btn_raw_view = QPushButton("Без фильтров")
        self.btn_raw_view.setObjectName("btn_raw_view")
        self.btn_raw_view.setCursor(Qt.PointingHandCursor)
        self.btn_raw_view.setToolTip("Отключить все фильтры и показать исходные сырые данные детектора")
        self.btn_raw_view.clicked.connect(self.show_raw_unfiltered)
        corr_header.addWidget(self.btn_raw_view)

        self.btn_reset_corr = QPushButton("Сброс")
        style_icon(self.btn_reset_corr, "refresh")
        self.btn_reset_corr.setObjectName("btn_reset_corr")
        self.btn_reset_corr.setCursor(Qt.PointingHandCursor)
        self.btn_reset_corr.clicked.connect(self.reset_filters)
        corr_header.addWidget(self.btn_reset_corr)
        right_layout.addLayout(corr_header)

        self.lbl_corr_mode = QLabel("Коррекция исходного кадра")
        self.lbl_corr_mode.setObjectName("lbl_corr_mode_decoder")
        right_layout.addWidget(self.lbl_corr_mode)

        def card(title):
            group = QGroupBox(title)
            group_layout = QVBoxLayout(group)
            group_layout.setContentsMargins(8, 5, 8, 7)
            group_layout.setSpacing(4)
            right_layout.addWidget(group)
            return group_layout

        deck = QFrame()
        deck.setObjectName("level_deck")
        deck_row = QHBoxLayout(deck)
        deck_row.setContentsMargins(12, 8, 12, 10)
        deck_row.setSpacing(12)
        graph = QVBoxLayout()
        levels_layout = QVBoxLayout()
        overview_layout = QVBoxLayout()
        for column, title, stretch in (
            (graph, "Гистограмма", 4),
            (levels_layout, "Яркость и гамма", 5),
            (overview_layout, "Обзор панорамы", 7),
        ):
            heading = QLabel(title)
            heading.setProperty("deckTitle", True)
            column.addWidget(heading)
            deck_row.addLayout(column, stretch)
        self.overview = PanoramaOverview(self.viewport)
        overview_layout.addWidget(self.overview, 1)
        vp_layout.addWidget(deck)
        self.hist_widget = HistogramWidget()
        self.hist_widget.double_clicked_signal.connect(lambda: self.auto_adjust_levels('both'))
        graph.addWidget(self.hist_widget)

        hist_meta_row = QHBoxLayout()
        self.lbl_hist_range = QLabel("[0 - 65535]")
        self.lbl_hist_range.setObjectName("lbl_mono_small")
        self.cb_hist_log = QCheckBox("Лог. шкала")
        self.cb_hist_log.setToolTip("Логарифмическая шкала гистограммы")
        self.cb_hist_log.setChecked(self.hist_log_scale)
        self.cb_hist_log.setObjectName("lbl_log_scale")
        self.cb_hist_log.toggled.connect(self._on_histogram_scale)
        hist_meta_row.addWidget(self.lbl_hist_range)
        hist_meta_row.addStretch(1)
        hist_meta_row.addWidget(self.cb_hist_log)
        graph.addLayout(hist_meta_row)
        graph.addStretch(1)

        auto_lvl_row = QHBoxLayout()
        auto_lvl_row.setSpacing(4)

        self.btn_auto_black = QPushButton("Авто Ч")
        self.btn_auto_black.setObjectName("btn_auto_black")
        self.btn_auto_black.setCursor(Qt.PointingHandCursor)
        self.btn_auto_black.setToolTip("Автоматическое определение уровня черного (0.5%)")
        self.btn_auto_black.clicked.connect(lambda: self.auto_adjust_levels('black'))

        self.btn_auto_white = QPushButton("Авто Б")
        self.btn_auto_white.setObjectName("btn_auto_white")
        self.btn_auto_white.setCursor(Qt.PointingHandCursor)
        self.btn_auto_white.setToolTip("Автоматическое определение уровня белого (99.5%)")
        self.btn_auto_white.clicked.connect(lambda: self.auto_adjust_levels('white'))

        self.btn_auto_both = QPushButton("Авто Ч+Б")
        self.btn_auto_both.setObjectName("btn_auto_both")
        self.btn_auto_both.setCursor(Qt.PointingHandCursor)
        self.btn_auto_both.setToolTip("Автоматическое определение обоих уровней яркости")
        self.btn_auto_both.clicked.connect(lambda: self.auto_adjust_levels('both'))

        auto_lvl_row.addWidget(self.btn_auto_black)
        auto_lvl_row.addWidget(self.btn_auto_white)
        auto_lvl_row.addWidget(self.btn_auto_both)
        right_layout.addLayout(auto_lvl_row)

        # Ползунок уровня чёрного
        blk_row = QHBoxLayout()
        lbl_b = QLabel("Чёрный")
        lbl_b.setObjectName("lbl_param_name_blue")
        self.lbl_black_val = QLabel("0.0%")
        self.lbl_black_val.setObjectName("lbl_param_value_blue")
        blk_row.addWidget(lbl_b)
        blk_row.addWidget(self.lbl_black_val)
        levels_layout.addLayout(blk_row)

        self.sl_black = QSlider(Qt.Horizontal)
        self.sl_black.setRange(0, 990)
        self.sl_black.setValue(0)
        self.sl_black.valueChanged.connect(self._on_param_change)
        blk_row.insertWidget(1, self.sl_black, 1)

        # Ползунок уровня белого
        wht_row = QHBoxLayout()
        lbl_w = QLabel("Белый")
        lbl_w.setObjectName("lbl_param_name_red")
        self.lbl_white_val = QLabel("100.0%")
        self.lbl_white_val.setObjectName("lbl_param_value_red")
        wht_row.addWidget(lbl_w)
        wht_row.addWidget(self.lbl_white_val)
        levels_layout.addLayout(wht_row)

        self.sl_white = QSlider(Qt.Horizontal)
        self.sl_white.setRange(10, 1000)
        self.sl_white.setValue(1000)
        self.sl_white.valueChanged.connect(self._on_param_change)
        wht_row.insertWidget(1, self.sl_white, 1)

        clip_hl_row = QHBoxLayout()
        self.cb_hl_black = QCheckBox("Подсветка Ч")
        self.cb_hl_black.setToolTip("Окрашивать пиксели на уровне чёрного в синий цвет (только на экране)")
        self.cb_hl_black.toggled.connect(self._on_param_change)

        self.cb_hl_white = QCheckBox("Подсветка Б")
        self.cb_hl_white.setToolTip("Окрашивать пиксели на уровне белого (пересвет) в красный цвет (только на экране)")
        self.cb_hl_white.toggled.connect(self._on_param_change)

        clip_hl_row.addWidget(self.cb_hl_black)
        clip_hl_row.addWidget(self.cb_hl_white)
        right_layout.addLayout(clip_hl_row)

        tone_layout = card("Тонопередача и фильтры")
        gamma_row = QHBoxLayout()
        lbl_g = QLabel("Гамма")
        lbl_g.setObjectName("lbl_param_name")
        self.lbl_gamma_val = QLabel(f"{self.gamma_pct}%")
        self.lbl_gamma_val.setObjectName("lbl_param_value")
        gamma_row.addWidget(lbl_g)
        self.lbl_gamma_val.setParent(deck)
        self.lbl_gamma_val.hide()
        gamma_row.addSpacing(44)
        levels_layout.addLayout(gamma_row)

        self.sl_gamma = QSlider(Qt.Horizontal)
        self.sl_gamma.setRange(30, 220)
        self.sl_gamma.setSingleStep(5)
        self.sl_gamma.setPageStep(5)
        self.sl_gamma.setValue(self.gamma_pct)
        self.sl_gamma.valueChanged.connect(self._on_param_change)
        gamma_row.insertWidget(1, self.sl_gamma, 1)

        # Exact keyboard entry uses the same slider steps as mouse adjustments.
        for label in (lbl_b, lbl_w, lbl_g):
            label.setFixedWidth(58)
        for value in (self.lbl_black_val, self.lbl_white_val):
            value.setFixedWidth(44)
            value.setToolTip("Порог в исходных уровнях яркости")
        self.level_editors = []
        for slider, row, divisor, step, title in (
            (self.sl_black, blk_row, 10, 0.1, "Уровень чёрного"),
            (self.sl_white, wht_row, 10, 0.1, "Уровень белого"),
            (self.sl_gamma, gamma_row, 1, 5, "Гамма"),
        ):
            editor = LevelSpinBox()
            editor.setObjectName("level_value")
            editor.setDecimals(1 if divisor == 10 else 0)
            editor.setRange(slider.minimum() / divisor, slider.maximum() / divisor)
            editor.setSingleStep(step)
            editor.setSuffix(" %")
            editor.setValue(slider.value() / divisor)
            editor.setKeyboardTracking(False)
            editor.setAccessibleName(title)
            editor.setAlignment(Qt.AlignRight)
            editor.setFixedWidth(102)
            def commit(s=slider, e=editor, d=divisor, quantum=step):
                s.setValue(round(round(e.value() / quantum) * quantum * d))
                e.setValue(s.value() / d)
            editor.editingFinished.connect(commit)
            editor.valueChanged.connect(lambda val, s=slider, d=divisor, q=step:
                                        s.setValue(round(round(val / q) * q * d)))
            row.insertWidget(1, editor)
            self.level_editors.append((slider, editor, divisor))
        levels_layout.addStretch(1)

        clahe_row = QHBoxLayout()
        lbl_c = QLabel("Контраст CLAHE:")
        lbl_c.setObjectName("lbl_param_name")
        self.lbl_clip_val = QLabel(f"{self.clip_limit:.1f}")
        self.lbl_clip_val.setObjectName("lbl_param_value")
        clahe_row.addWidget(lbl_c)
        clahe_row.addStretch(1)
        clahe_row.addWidget(self.lbl_clip_val)
        tone_layout.addLayout(clahe_row)

        self.sl_clip = QSlider(Qt.Horizontal)
        self.sl_clip.setRange(5, 80)
        self.sl_clip.setSingleStep(1)
        self.sl_clip.setValue(int(self.clip_limit * 10))
        self.sl_clip.valueChanged.connect(self._on_param_change)
        tone_layout.addWidget(self.sl_clip)

        self.cb_clahe = QCheckBox("Адаптивная эквализация CLAHE")
        self.cb_clahe.setChecked(self.use_clahe)
        self.cb_clahe.toggled.connect(self._on_param_change)
        tone_layout.addWidget(self.cb_clahe)

        self.cb_dead_pixels = QCheckBox("Карта битых пикселей · 3×3")
        self.cb_dead_pixels.setToolTip("Устранение одиночных битых пикселей и импульсного шума детектора")
        self.cb_dead_pixels.setChecked(self.dead_pixel_filter)
        self.cb_dead_pixels.toggled.connect(self._on_param_change)
        tone_layout.addWidget(self.cb_dead_pixels)

        flt_row = QHBoxLayout()
        lbl_flt = QLabel("Резкость:")
        lbl_flt.setObjectName("lbl_param_name")
        flt_row.addWidget(lbl_flt)
        self.combo_detail_filter = ThemeComboBox()
        self.combo_detail_filter.addItems([
            "Выкл (Без фильтра)",
            "Фильтр 1 (Мягкая резкость)",
            "Фильтр 2 (Контуры дефектов)",
        ])
        self.combo_detail_filter.currentIndexChanged.connect(self._on_param_change)
        flt_row.addWidget(self.combo_detail_filter, stretch=1)
        tone_layout.addLayout(flt_row)

        lut_row = QHBoxLayout()
        lbl_lut = QLabel("Палитра:")
        lbl_lut.setObjectName("lbl_param_name")
        lut_row.addWidget(lbl_lut)
        self.combo_lut = ThemeComboBox()
        self.combo_lut.setToolTip("Псевдоцветовая палитра экрана для выявления утонений стенки")
        self.combo_lut.addItems([
            "Монохром (Стандарт Ч/Б)",
            "Костная шкала (Bone)",
            "Тепловая карта (Jet)",
            "Спектр (Turbo)",
            "Контраст утонений (Inferno)",
        ])
        self.combo_lut.currentIndexChanged.connect(self._on_param_change)
        lut_row.addWidget(self.combo_lut, stretch=1)
        tone_layout.addLayout(lut_row)

        geometry_layout = card("Геометрия")
        self.cb_invert = QCheckBox("Инверсия (Негатив / Позитив)")
        self.cb_invert.setToolTip("Поменять полярность декодированного кадра · I")
        self.cb_invert.setChecked(self.invert)
        self.cb_invert.toggled.connect(self._on_param_change)
        geometry_layout.addWidget(self.cb_invert)

        geom_row = QHBoxLayout()
        self.cb_flip_h = QCheckBox("Слева направо")
        self.cb_flip_h.setToolTip("Зеркальное отражение относительно вертикальной оси")
        self.cb_flip_h.setChecked(self.flip_h)
        self.cb_flip_h.toggled.connect(self._on_param_change)
        self.cb_flip_v = QCheckBox("Сверху вниз")
        self.cb_flip_v.setToolTip("Зеркальное отражение относительно горизонтальной оси")
        self.cb_flip_v.setChecked(self.flip_v)
        self.cb_flip_v.toggled.connect(self._on_param_change)
        geom_row.addWidget(self.cb_flip_h)
        geom_row.addWidget(self.cb_flip_v)
        geometry_layout.addLayout(geom_row)

        rot_row = QHBoxLayout()
        lbl_r = QLabel("Поворот:")
        lbl_r.setObjectName("lbl_param_name")
        rot_row.addWidget(lbl_r)
        self.btn_rot_ccw = QPushButton("−90°")
        self.btn_rot_ccw.setObjectName("btn_mini")
        self.btn_rot_ccw.setCursor(Qt.PointingHandCursor)
        self.btn_rot_ccw.clicked.connect(self._rotate_90_ccw)
        rot_row.addWidget(self.btn_rot_ccw)

        self.btn_rot_90 = QPushButton("+90°")
        self.btn_rot_90.setObjectName("btn_mini")
        self.btn_rot_90.setCursor(Qt.PointingHandCursor)
        self.btn_rot_90.clicked.connect(self._rotate_90_cw)
        rot_row.addWidget(self.btn_rot_90)

        self.lbl_rot = QLabel("0°")
        self.lbl_rot.setObjectName("lbl_rot_value")
        self.lbl_rot.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.lbl_rot.setMinimumWidth(36)
        rot_row.addWidget(self.lbl_rot)
        geometry_layout.addLayout(rot_row)

        for value in (self.lbl_black_val, self.lbl_white_val, self.lbl_gamma_val, self.lbl_clip_val,
                      self.lbl_rot, self.lbl_hist_range):
            value.setProperty("monospace", True)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        style_icon(self.btn_auto_both, "levels")
        style_icon(self.btn_rot_ccw, "ccw")
        style_icon(self.btn_rot_90, "cw")
        right_layout.addStretch(1)

        right_scroll.setWidget(right_panel)
        right_container_layout.addWidget(right_scroll, stretch=1)

        main_splitter.addWidget(right_container)
        self.filters_toggle.toggled.connect(right_container.setVisible)
        right_container.hide()
        main_splitter.setStretchFactor(2, 1)
        main_splitter.setSizes([44, 280, 1000, 365])

    # --------------------------------------------------------------------------
    # Живой денситометр: GL (Gray Level) и SNR (20x55 ISO 17635-2) без фризов
    # --------------------------------------------------------------------------
    def _refresh_after_correction(self):
        self.render_viewport(preserve_view=True)
        self._update_source_counts()

    def _shutdown_preview(self):
        self._preview_poll.stop()
        self._preview_pool.shutdown(wait=False, cancel_futures=True)

    def _correction_request(self):
        orientation = dict(rotation_deg=self.rotation_deg, flip_h=self.flip_h, flip_v=self.flip_v)
        tone = dict(use_clahe=self.use_clahe, gamma_pct=self.gamma_pct,
                    clip_limit=self.clip_limit, black_pct=self.black_pct, white_pct=self.white_pct,
                    detail_filter_mode=self.detail_filter_mode)
        overlay = dict(lut_mode=self.lut_mode, highlight_black=self.highlight_black,
                       highlight_white=self.highlight_white)
        return orientation | tone, overlay

    def _preview_key(self, request):
        if self.selected_source != 'decoder' or not 0 <= self.selected_index < len(self.raw_frames):
            return None
        return (id(self.raw_frames[self.selected_index]), self.invert, self.dead_pixel_filter,
                self.viewport.native_detail, *request[0].values(), *request[1].values())

    @staticmethod
    def _correct_preview(raw, signal_range, settings, overlay):
        clipping = overlay['highlight_black'] or overlay['highlight_white']
        corrected = DicomDecoderCore.apply_corrections(raw, invert=False, signal_range=signal_range,
                                                        return_clip_masks=clipping, **settings)
        array, low, high = corrected if clipping else (corrected, None, None)
        return DicomDecoderCore.apply_lut_and_clipping_overlay(array, low_mask=low, high_mask=high, **overlay)

    def _request_preview(self):
        if self._preview_future is not None:
            # The next poll compares settings and submits just the latest change.
            return
        request = self._correction_request()
        key = self._preview_key(request)
        if key is None:
            self._refresh_after_correction()
            return
        plane, signal_range = self._measurement_frame()
        raw = plane if self.viewport.native_detail else self._get_measurement_preview()
        self._preview_future = key, self._preview_pool.submit(self._correct_preview, raw, signal_range, *request)
        self._preview_poll.start()

    def _poll_preview(self):
        if self._preview_future is None:
            return
        key, future = self._preview_future
        if not future.done():
            return
        self._preview_poll.stop()
        self._preview_future = None
        latest = self._preview_key(self._correction_request())
        if latest is None:
            return
        if key != latest:
            self._request_preview()
            return
        try:
            self._preview_display = key, future.result()
            self._refresh_after_correction()
        except Exception as exc:
            self.append_log(f"[ОШИБКА] Предпросмотр коррекции: {exc}")
        finally:
            self._preview_display = None

    def _measurement_frame(self):
        raw = self.raw_frames[self.selected_index]
        key = (id(raw), self.dead_pixel_filter, self.invert)
        if self._measurement_cache is None or self._measurement_cache[0] != key:
            plane = DicomDecoderCore.measurement_plane(raw, self.dead_pixel_filter, self.invert)
            self._measurement_cache = (key, plane, (float(plane.min()), float(plane.max())))
            self.preview_cache.clear()
        return self._measurement_cache[1:]

    def _oriented_measurement(self):
        plane, _ = self._measurement_frame()
        return DicomDecoderCore.orient_array(plane, self.rotation_deg, self.flip_v, self.flip_h)

    def _on_cursor_moved_over_image(self, ix: int, iy: int):
        if ix < 0 or iy < 0:
            self.lbl_status_cursor.setText("Курсор вне снимка")
            return
        if self.selected_source == 'decoder' and 0 <= self.selected_index < len(self.raw_frames):
            oriented = self._oriented_measurement()
            h, w = oriented.shape[:2]
            if 0 <= ix < w and 0 <= iy < h:
                wh, ww = min(20, h), min(55, w)
                top = min(max(0, iy - wh // 2), h - wh)
                left = min(max(0, ix - ww // 2), w - ww)
                patch = oriented[top:top + wh, left:left + ww]
                noise = float(patch.std(dtype=np.float64))
                mean = float(patch.mean(dtype=np.float64))
                snr = f"{mean / noise:.1f}" if noise else ("∞" if mean else "—")
                bits = self.raw_frames[self.selected_index].dtype.itemsize * 8
                self.lbl_status_cursor.setText(
                    f"Курсор: X={ix}, Y={iy}  |  GL ({bits}-бит): {oriented[iy, ix]:g}  |  SNR ({wh}×{ww}): {snr}"
                )
                return
        self.lbl_status_cursor.setText(f"Курсор: X={ix}, Y={iy}")

    # --------------------------------------------------------------------------
    # Автоподстройка уровней чёрного/белого и контраст по области интереса (ROI)
    # --------------------------------------------------------------------------
    def _on_roi_button_toggled(self, checked: bool):
        self.viewport.set_roi_mode(checked)
        self.hand_tool.setChecked(not checked)
        if checked:
            self.append_log("[ROI] Выделите мышью прямоугольную область на снимке для расчёта максимального контраста.")

    def _on_roi_box_selected(self, x1: int, y1: int, x2: int, y2: int):
        self.btn_roi_mode.setChecked(False)
        if self.selected_source != 'decoder' or not (0 <= self.selected_index < len(self.raw_frames)):
            return

        oriented = self._oriented_measurement()
        _, (mn, mx) = self._measurement_frame()
        span = mx - mn
        if span <= 0:
            return

        roi_patch = oriented[y1:y2, x1:x2]
        if roi_patch.size < 10:
            return

        p_low, p_high = np.percentile(roi_patch, [0.5, 99.5])
        self._apply_calculated_levels(p_low, p_high, mn, span, mode='both')
        self.append_log(f"[ROI] Контраст оптимизирован по выделенной области ({x2 - x1}×{y2 - y1} пкс).")

    def auto_adjust_levels(self, mode: str = 'both'):
        """Автоматическое определение уровня чёрного и/или белого по гистограмме 16-бит кадра."""
        if self.active_worker is not None or self.selected_source != 'decoder' or not (0 <= self.selected_index < len(self.raw_frames)):
            return

        plane, (mn, mx) = self._measurement_frame()
        span = mx - mn
        if span <= 0:
            return

        p_low, p_high = np.percentile(plane, [0.5, 99.5])
        self._apply_calculated_levels(p_low, p_high, mn, span, mode=mode)

    def _apply_calculated_levels(self, p_low: float, p_high: float, mn: float, span: float, mode: str):
        self.is_restoring = True
        try:
            if mode in ('black', 'both'):
                upper_bound = self.white_pct - 1.0 if mode == 'black' else 99.0
                candidate = 100.0 * (p_low - mn) / span
                self.black_pct = round(max(0.0, min(upper_bound, candidate)), 1)
                self.sl_black.setValue(int(round(self.black_pct * 10)))

            if mode in ('white', 'both'):
                self.white_pct = round(max(self.black_pct + 1.0, min(100.0, ((p_high - mn) / span) * 100.0)), 1)
                self.sl_white.setValue(int(round(self.white_pct * 10)))
        finally:
            self.is_restoring = False

        self.panoramas_dirty = True
        self._refresh_after_correction()
        self.save_session_state()

    # --------------------------------------------------------------------------
    # Управление сессиями и Стартовый экран
    # --------------------------------------------------------------------------
    def _show_welcome_screen(self):
        sessions = []
        if os.path.exists(APP_WORKSPACE_DIR):
            for d in sorted(os.listdir(APP_WORKSPACE_DIR), reverse=True):
                if d.startswith('session_') and d != SESSION_ID:
                    s_path = os.path.join(APP_WORKSPACE_DIR, d)
                    has_data = any(len(files) > 0 for _, _, files in os.walk(s_path))
                    if has_data:
                        sessions.append(d)
                    else:
                        shutil.rmtree(s_path, ignore_errors=True)

        dlg = WelcomeDialog(sessions, self)
        accepted = dlg.exec() == QDialog.Accepted
        if accepted and dlg.selected_session:
            update_session_globals(dlg.selected_session)
            ensure_workspace_dirs()
            self.restore_session_state()
            self.append_log(f"[СИСТЕМА] Загружена сохранённая сессия: {SESSION_ID}")
        else:
            ensure_workspace_dirs()
            self.append_log(f"[СИСТЕМА] Начата новая сессия: {SESSION_ID}")
            if accepted and dlg.open_file:
                self.action_open_file()
        self._update_source_counts()

    def append_log(self, text: str):
        self.log_box.appendPlainText(text)
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _frame_settings(self):
        return {name: getattr(self, name) for name in FRAME_SETTINGS}

    def _remember_decoder_frame(self):
        entry = self._input_files.get(self.current_file_path)
        if entry is None or not self.raw_frames:
            return
        if self.selected_source == 'decoder' and 0 <= self.selected_index < len(self.raw_frames):
            self._decoder_index = self.selected_index
        entry["index"] = self._decoder_index
        entry["frames"][str(self._decoder_index)] = dict(self._frame_settings(), dirty=self.panoramas_dirty)

    def _activate_decoder_frame(self, index):
        self._decoder_index = index
        entry = self._input_files.get(self.current_file_path, {})
        state = entry.get("frames", {}).get(str(index), entry.get("defaults", {}))
        self._apply_frame_settings(state, state.get("dirty", True))

    def _apply_frame_settings(self, settings, dirty):
        previous = self.is_restoring
        self.is_restoring = True
        try:
            for name, default in self._default_frame_settings.items():
                setattr(self, name, type(default)(settings.get(name, default)))
            self.rotation_deg %= 360
            self.panoramas_dirty = bool(dirty)
            for widget, value in (
                (self.cb_invert, self.invert), (self.cb_clahe, self.use_clahe),
                (self.cb_flip_h, self.flip_h), (self.cb_flip_v, self.flip_v),
                (self.cb_hist_log, self.hist_log_scale), (self.cb_hl_black, self.highlight_black),
                (self.cb_hl_white, self.highlight_white), (self.cb_dead_pixels, self.dead_pixel_filter),
            ):
                widget.setChecked(value)
            self.combo_detail_filter.setCurrentIndex(self.detail_filter_mode)
            self.combo_lut.setCurrentIndex(self.lut_mode)
            self.sl_gamma.setValue(self.gamma_pct)
            self.sl_clip.setValue(int(round(self.clip_limit * 10)))
            self.sl_black.setValue(int(round(self.black_pct * 10)))
            self.sl_white.setValue(int(round(self.white_pct * 10)))
            self.lbl_rot.setText(f"{self.rotation_deg}°")
            self.lbl_gamma_val.setText(f"{self.gamma_pct}%")
            self.lbl_clip_val.setText(f"{self.clip_limit:.1f}")
            self.lbl_black_val.setText(f"{self.black_pct:.1f}%")
            self.lbl_white_val.setText(f"{self.white_pct:.1f}%")
            self._sync_level_editors()
        finally:
            self.is_restoring = previous

    def save_session_state(self):
        if self.is_restoring:
            return
        self._remember_view()
        self._remember_decoder_frame()
        state = {
            'input_files': self._input_files,
            'view_positions': self._view_positions,
            'source_selections': self._source_selections,
            'current_file_path': self.current_file_path,
            'current_file_name': self.current_file_name,
            'selected_source': self.selected_source,
            'selected_index': self.selected_index,
            'invert': self.invert,
            'use_clahe': self.use_clahe,
            'flip_h': self.flip_h,
            'flip_v': self.flip_v,
            'rotation_deg': self.rotation_deg,
            'gamma_pct': self.gamma_pct,
            'clip_limit': self.clip_limit,
            'black_pct': self.black_pct,
            'white_pct': self.white_pct,
            'hist_log_scale': self.hist_log_scale,
            'highlight_black': self.highlight_black,
            'highlight_white': self.highlight_white,
            'dead_pixel_filter': self.dead_pixel_filter,
            'detail_filter_mode': self.detail_filter_mode,
            'lut_mode': self.lut_mode,
            'panoramas_dirty': self.panoramas_dirty,
            'cut_outdated': self._cut_outdated,
            'detection_outdated': self._detection_outdated,
        }
        try:
            os.makedirs(DIR_CACHE, exist_ok=True)
            target = Path(DIR_CACHE) / 'autosave.json'
            staged = target.with_suffix('.json.tmp')
            staged.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
            staged.replace(target)
        except OSError as exc:
            self.append_log(f"[ОШИБКА] Автосохранение: {exc}")

    def restore_session_state(self):
        autosave_path = Path(DIR_CACHE) / 'autosave.json'
        if not autosave_path.exists():
            return
        try:
            state = json.loads(autosave_path.read_text(encoding='utf-8'))
            self.is_restoring = True
            self._apply_frame_settings(state, state.get('panoramas_dirty', False))
            self._cut_outdated = bool(state.get('cut_outdated', False))
            self._detection_outdated = bool(state.get('detection_outdated', False))
            cut = read_record(Path(DIR_DEFECT_TILES) / CUT_FILE)
            detection = read_record(Path(DIR_DETECTION) / DETECTION_FILE)
            if cut.get("revision") and _image_count(DIR_DETECTION):
                self._detection_outdated |= cut.get("revision") != detection.get("cut_revision")

            self.current_file_path = state.get('current_file_path')
            self.current_file_name = state.get('current_file_name')
            source = state.get('selected_source', 'decoder')
            saved_idx = int(state.get('selected_index', 0))
            self._input_files = {}
            files = state.get("input_files", {})
            if isinstance(files, dict):
                for path, entry in files.items():
                    if not isinstance(path, str) or not isinstance(entry, dict):
                        continue
                    frames = entry.get("frames")
                    defaults = entry.get("defaults")
                    index = entry.get("index")
                    self._input_files[path] = {
                        "index": index if type(index) is int else 0,
                        "frames": {i: value for i, value in frames.items() if isinstance(value, dict)}
                                  if isinstance(frames, dict) else {},
                        "defaults": defaults if isinstance(defaults, dict) else {},
                    }
            if isinstance(self.current_file_path, str):
                self._input_files.setdefault(self.current_file_path, {
                    "index": saved_idx if source == 'decoder' else 0, "frames": {},
                    "defaults": dict(self._frame_settings(), dirty=self.panoramas_dirty),
                })
            self._refresh_input_list()
            positions = state.get('view_positions')
            selections = state.get('source_selections')
            self._view_positions = positions if isinstance(positions, dict) else {}
            self._source_selections = selections if isinstance(selections, dict) else {}
            self._displayed_view = None
        except (OSError, ValueError, AttributeError, TypeError, OverflowError) as exc:
            self._show_failure("Восстановление сессии", str(exc))
            return
        finally:
            self.is_restoring = False

        def restore_selection():
            self._set_source_combo_by_key(source)
            self.selected_index = 0
            self.refresh_file_list()
            self._restore_source_row(saved_idx)
            if self.selected_source == 'decoder' and self.raw_frames:
                self._activate_decoder_frame(self.selected_index)
            self._load_defects_for_selected_file()
            self._update_controls_lock()
            self.render_viewport()

        if isinstance(self.current_file_path, str) and Path(self.current_file_path).is_file():
            self.load_local_file_from_path(self.current_file_path, notify=False, reset_params=False,
                                           render_now=False, after=restore_selection)
        else:
            restore_selection()
            if self.current_file_path:
                self.append_log("[ОШИБКА] Исходный снимок недоступен. Файлы сессии доступны через список этапов.")

    # --------------------------------------------------------------------------
    # Открытие файлов и импорт моделей
    # --------------------------------------------------------------------------
    def _refresh_input_list(self):
        self.input_select.blockSignals(True)
        try:
            self.input_select.clear()
            if not self._input_files:
                self.input_select.addItem("Исходные снимки не открыты")
            names = Counter(Path(path).name.casefold() for path in self._input_files)
            for path in self._input_files:
                file = Path(path)
                label = file.name
                if names[label.casefold()] > 1:
                    label = f"{label} · {file.parent}"
                self.input_select.addItem(label, path)
                self.input_select.setItemData(self.input_select.count() - 1, path, Qt.ToolTipRole)
            if self._input_files:
                self.input_select.setCurrentIndex(self.input_select.findData(self.current_file_path))
            self.input_select.setToolTip(self.current_file_path or "Исходные снимки сессии")
        finally:
            self.input_select.blockSignals(False)
        self.input_select.setEnabled(bool(self._input_files) and self.active_worker is None)

    def _select_input_file(self, index):
        path = self.input_select.itemData(index)
        if path and path != self.current_file_path and self.active_worker is None:
            self._load_sources([path], on_failure=self._refresh_input_list)

    def _add_input_files(self, paths):
        existing = {os.path.normcase(path): path for path in self._input_files}
        selected = {}
        added = []
        for path in paths:
            try:
                resolved = str(Path(path).resolve())
            except (OSError, RuntimeError) as exc:
                self.append_log(f"[ОШИБКА] {path}: {exc}")
                continue
            canonical = existing.setdefault(os.path.normcase(resolved), resolved)
            if canonical not in self._input_files:
                self._input_files[canonical] = {"index": 0, "frames": {}}
                added.append(canonical)
            selected[canonical] = None
        if not selected:
            return
        self._refresh_input_list()
        if len(self._input_files) > 1:
            self.drawer_toggle.setChecked(True)
        self.save_session_state()
        candidates = added or list(selected)
        if candidates[0] == self.current_file_path and self.raw_frames:
            self._navigate_source('decoder')
        else:
            self._load_sources(candidates, on_failure=self._refresh_input_list)

    def action_open_file(self):
        if self.active_worker is not None:
            return
        folder = Path(self.current_file_path).parent if self.current_file_path else Path.home()
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Добавить снимки в сессию", str(folder),
            "Рентгенограммы (*.dcm *.dicom *.dic *.tif *.tiff *.png *.jpg *.jpeg *.bmp);;Все файлы (*)",
        )
        if paths:
            self._add_input_files(paths)

    def action_open_folder(self):
        if self.active_worker is not None:
            return
        folder = QFileDialog.getExistingDirectory(
            self, "Папка с рентгенограммами",
            str(Path(self.current_file_path).parent) if self.current_file_path else os.path.expanduser("~"),
        )
        if not folder:
            return

        def operation(_progress, _log, cancel):
            paths = []
            with os.scandir(folder) as entries:
                for entry in entries:
                    check_cancelled(cancel)
                    if entry.is_file() and Path(entry.name).suffix.lower() in SOURCE_EXTENSIONS:
                        paths.append(entry.path)
            if not paths:
                raise ValueError("В этой папке нет рентгенограмм поддерживаемых форматов.")
            return sorted(paths, key=str.casefold)

        def success(paths):
            if not self._close_after_worker:
                self._add_input_files(paths)

        self._start_job('prepare', 'Открытие папки', operation, success)

    def action_import_digit_model(self):
        self._import_model("Модель меток", DIR_DIGIT_MODEL)

    def action_import_defect_model(self):
        self._import_model("Модель дефектов", DIR_DEFECT_MODEL)

    def _import_model(self, label, folder):
        if self.active_worker is not None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, f"{label} · Выберите веса", os.path.expanduser("~"), "PyTorch (*.pt)"
        )
        if not path:
            return
        target = Path(folder) / 'best.pt'

        def operation(_progress, _log, cancel):
            return install_yolo_weights(Path(path), target, cancel)

        def success(_result):
            self.update_models_status_label()
            self.append_log(f"[СИСТЕМА] ✓ {label}: веса обновлены")
            if not self._close_after_worker:
                QMessageBox.information(self, "Импорт весов", f"{label}: веса обновлены.")

        self._start_job('weights', "Импорт весов", operation, success)

    def load_local_file_from_path(self, path: str, notify=True, reset_params=True, render_now=True, after=None):
        return self._load_sources([path], notify=notify, restore=not reset_params, render_now=render_now,
                                  after=after, on_failure=after)

    def _load_sources(self, paths, notify=True, restore=False, render_now=True, after=None, on_failure=None):
        if self.active_worker is not None:
            return False
        if not restore:
            self._remember_view()
            self._remember_decoder_frame()

        def operation(_progress, log, cancel):
            for path in paths:
                check_cancelled(cancel)
                try:
                    frames, _ = DicomDecoderCore.load_images_from_path(path)
                    if not frames:
                        raise ValueError("Файл не содержит изображений")
                except (OSError, ValueError, RuntimeError, ImportError) as exc:
                    log(f"[ОШИБКА] Декодер · {Path(path).name}: {exc}")
                    continue
                check_cancelled(cancel)
                return path, frames[:MAX_FRAMES_IN_MEMORY], len(frames)
            if len(paths) == 1:
                raise ValueError(f"Не удалось прочитать «{Path(paths[0]).name}». Проверьте формат и целостность.")
            raise ValueError("Не удалось прочитать выбранные снимки. Подробности в журнале.")

        def success(result):
            path, self.raw_frames, count = result
            self._render_debounce_timer.stop()
            self.preview_cache.clear()
            self._measurement_cache = None
            self._preview_display = None
            self._displayed_view = None
            self.hist_widget.set_histogram_data(None, False, 0, 100, self.hist_log_scale)
            self.current_file_path = path
            self.current_file_name = os.path.basename(path)
            entry = self._input_files.setdefault(path, {"index": 0, "frames": {}})
            index = max(0, min(len(self.raw_frames) - 1, entry["index"]))
            self._activate_decoder_frame(index)
            self._refresh_input_list()
            if after:
                after()
            else:
                self._set_source_combo_by_key('decoder')
                self.selected_index = index
                self.refresh_file_list()
                if render_now:
                    self.render_viewport()
            self._update_controls_lock()
            if notify:
                self.append_log(f"[ДЕКОДЕР] {self.current_file_name} · {len(self.raw_frames)} кадр. · {self.raw_frames[0].dtype}")
                if count > MAX_FRAMES_IN_MEMORY:
                    QMessageBox.warning(self, "Лимит кадров",
                                        f"В файле {count} кадров. Загружены первые {MAX_FRAMES_IN_MEMORY}.")
                self.save_session_state()

        return self._start_job('prepare', 'Чтение снимка', operation, success,
                               notify=notify, on_failure=on_failure)

    def _get_measurement_preview(self) -> np.ndarray:
        idx = self.selected_index
        if idx not in self.preview_cache:
            raw, _ = self._measurement_frame()
            h, w = raw.shape[:2]
            MAX_PREVIEW_W, MAX_PREVIEW_H = 24000, 4000
            if w > MAX_PREVIEW_W or h > MAX_PREVIEW_H:
                scale = min(MAX_PREVIEW_W / w, MAX_PREVIEW_H / h)
                self.preview_cache[idx] = cv2.resize(raw, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            else:
                self.preview_cache[idx] = raw
        return self.preview_cache[idx]

    # --------------------------------------------------------------------------
    # Сохранение в рабочую область и экспорт на ПК
    # --------------------------------------------------------------------------
    def save_current_frame(self):
        if self.selected_source != 'decoder' or not 0 <= self.selected_index < len(self.raw_frames):
            return False
        return self.save_to_workspace(frame_index=self.selected_index)

    def save_to_workspace(self, silent=False, after=None, *, frame_index=None):
        if self.active_worker is not None:
            return False
        if not self.raw_frames:
            self._show_failure("Сохранение панорам", "Откройте снимок, чтобы сохранить панорамы.", not silent)
            return False
        if frame_index is not None and not 0 <= frame_index < len(self.raw_frames):
            return False

        self._remember_decoder_frame()
        entry = self._input_files.get(self.current_file_path)
        profiles = entry["frames"] if entry is not None else {}
        defaults = self._frame_settings()
        indices = range(len(self.raw_frames)) if frame_index is None else (frame_index,)
        frames = [(index + 1, self.raw_frames[index], dict(profiles.get(str(index), defaults)))
                  for index in indices]
        source_name = self.current_file_name
        source_path = Path(self.current_file_path) if self.current_file_path else None
        origin = source_key(source_path) if source_path else None
        stem = Path(source_name or "frame").stem
        stem = "".join(c for c in stem if c.isalnum() or c in (' ', '-', '_')).strip() or "frame"
        target = Path(DIR_DEFECT_PANORAMAS)

        def operation(progress, _log, cancel):
            target.parent.mkdir(parents=True, exist_ok=True)
            prior = read_record(target / PANORAMA_FILE).get("files", {})
            source = file_identity(source_path) if source_path and source_path.is_file() else {"name": source_name}
            existing = list(target.iterdir()) if target.is_dir() else []
            prefixes = {}
            for path in existing:
                name, separator, number = path.stem.rpartition('_')
                if path.suffix.lower() == '.png' and separator and len(number) == 3 and number.isdecimal():
                    prefixes[path.name] = name
            owned = [
                prefixes[name] for name, info in prior.items()
                if name in prefixes and (
                    (origin is not None and info.get("source_key") == origin)
                    or (not info.get("source_key") and info.get("source") == source)
                )
            ]
            if owned:
                base = owned[0]
            else:
                taken = {name.casefold() for name in prefixes.values()}
                base = stem
                suffix = 2
                while base.casefold() in taken:
                    base = f"{stem}_{suffix}"
                    suffix += 1
            replacing = {f"{base}_{index:03d}.png" for index, *_ in frames}

            with TemporaryDirectory(prefix='.panoramas-', dir=target.parent) as tmp:
                staged = Path(tmp) / 'files'
                staged.mkdir()
                for path in existing:
                    check_cancelled(cancel)
                    if path.name in replacing or (frame_index is None and prefixes.get(path.name) == base):
                        continue
                    if path.is_dir():
                        shutil.copytree(path, staged / path.name)
                    else:
                        # Existing images are immutable during publication.
                        try:
                            os.link(path, staged / path.name)
                        except OSError:
                            shutil.copy2(path, staged / path.name)
                prior = {name: info for name, info in prior.items() if (staged / name).is_file()}
                for step, (index, frame, profile) in enumerate(frames, 1):
                    check_cancelled(cancel)
                    settings = {name: profile[name] for name in PANORAMA_SETTINGS}
                    corrected = DicomDecoderCore.apply_corrections(frame, **settings)
                    panorama = staged / f"{base}_{index:03d}.png"
                    DicomDecoderCore.to_pil(corrected).save(panorama)
                    prior[panorama.name] = {"source": source, "source_key": origin, "frame": index,
                                            "correction": settings, "image": file_identity(panorama)}
                    progress(step, len(frames), f"Сохранение кадра {index} · {step}/{len(frames)}")
                check_cancelled(cancel)
                write_record(staged / PANORAMA_FILE, {"schema": 1, "files": prior})
                publish_directory(staged, target)

        def success(_):
            if entry is not None:
                for index, _, profile in frames:
                    profiles[str(index - 1)] = dict(profile, dirty=False)
            if self._decoder_index in indices:
                self.panoramas_dirty = False
            self._cut_outdated = bool(image_paths(DIR_DEFECT_TILES))
            self._detection_outdated = bool(image_paths(DIR_DETECTION))
            self.append_log(f"[ДЕКОДЕР] ✓ Сохранено панорам: {len(frames)}")
            self.save_session_state()
            if self.selected_source == 'panoramas':
                self.refresh_file_list()
                self.render_viewport()
            if after and not self._close_after_worker:
                after()

        return self._start_job('prepare', 'Сохранение панорам', operation, success, notify=not silent)

    def _protocol_path(self):
        return Path(DIR_DETECTION) / 'protocol.html'

    def _word_protocols(self):
        latest = {}
        folder = Path(CURRENT_SESSION_DIR) / "Протоколы"
        for path in sorted(folder.glob("protocol_*.docx")):
            group = path.stem.rsplit("_", 3)[0]
            latest[group] = path
        return latest

    def _word_protocol_path(self):
        protocols = self._word_protocols()
        current = protocols.get(f"protocol_{source_key(self.current_file_path)}") if self.current_file_path else None
        if current or len(self._input_files) > 1:
            return current
        return protocols.get("protocol")

    def _available_protocol_path(self):
        word = self._word_protocol_path()
        return word or (self._protocol_path() if len(self._input_files) <= 1 else None)

    def _protocol_is_current(self, path=None):
        path = path or self._available_protocol_path()
        if path is None or not path.is_file():
            return False
        dependencies = (Path(DIR_DETECTION) / REVIEW_FILE, Path(DIR_DETECTION) / DETECTION_FILE)
        modified = path.stat().st_mtime_ns
        return all(not item.is_file() or modified >= item.stat().st_mtime_ns for item in dependencies)

    def open_protocol(self):
        path = self._available_protocol_path()
        if self._protocol_is_current(path) and not (self._detection_outdated or self._cut_outdated):
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                self._show_failure("Открытие протокола", f"Не удалось открыть файл. Протокол сохранён в {path}.")

    def start_protocol(self):
        if self.active_worker is not None:
            return
        if self._cut_outdated or self._detection_outdated:
            self._show_failure("Протокол", "Обновите нарезку и детекцию перед созданием протокола.")
            return
        results, tiles, session, source = DIR_DETECTION, DIR_DEFECT_TILES, SESSION_ID, self.current_file_name

        output = Path(CURRENT_SESSION_DIR) / "Протоколы"
        origin = source_key(self.current_file_path) if self.current_file_path else None
        html_source = "Сессия с несколькими исходниками" if len(self._input_files) > 1 else source

        def operation(progress, _log, cancel):
            path = generate_word_protocol(results, tiles, source, output, progress, cancel, origin=origin)
            _, issues = generate_protocol(results, tiles, session, html_source, progress, cancel)
            return path, issues

        def success(result):
            path, issues = result
            self.append_log(f"[ОТЧЁТ] ✓ Протокол сохранён: {path}")
            if self._close_after_worker:
                return
            details = f"\nЗамечаний к данным: {issues}." if issues else ""
            if QMessageBox.question(self, "Протокол готов", f"Протокол сохранён.{details}\nОткрыть документ?",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes:
                self.open_protocol()

        self._start_job('report', 'Формирование протокола', operation, success)

    def export_all_to_local_pc(self, after=None):
        if self.active_worker is not None:
            return False
        stages = tuple(Path(folder) for folder in (DIR_DEFECT_PANORAMAS, DIR_DEFECT_TILES, DIR_DETECTION)
                       if image_paths(folder) or (Path(folder) / 'protocol.html').is_file())
        if not stages:
            self._show_failure("Экспорт", "В рабочих папках нет файлов для экспорта.")
            return False
        target_parent = QFileDialog.getExistingDirectory(self, "Куда экспортировать рабочие файлы",
                                                         os.path.expanduser("~"))
        if not target_parent:
            return False

        stale = {"panoramas": False, "cutting": self._cut_outdated,
                 "detection": self._detection_outdated or self._cut_outdated}
        regenerate = self._protocol_path().is_file() and not self._protocol_is_current(self._protocol_path()) and not stale["detection"]
        word_protocols = list(self._word_protocols().values())
        if word_protocols:
            stale["protocol"] = stale["detection"] or any(
                not self._protocol_is_current(path) for path in word_protocols
            )
        session, source = SESSION_ID, self.current_file_name
        html_source = "Сессия с несколькими исходниками" if len(self._input_files) > 1 else source

        def operation(progress, _log, cancel):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            parent = Path(target_parent)
            export = parent / f"WorkerEXP_Results_{stamp}"
            with TemporaryDirectory(prefix='.WorkerEXP-', dir=parent) as tmp:
                staged = Path(tmp) / 'export'
                staged.mkdir()
                for index, folder in enumerate(stages, 1):
                    check_cancelled(cancel)
                    shutil.copytree(folder, staged / folder.name)
                    progress(index, len(stages), f"Экспорт · {index}/{len(stages)}")
                check_cancelled(cancel)
                if regenerate:
                    generate_protocol(staged / "09_detection_results", staged / "06_defect_tiles",
                                      session, html_source, progress, cancel)
                for index, report in enumerate(word_protocols, 1):
                    check_cancelled(cancel)
                    name = "protocol.docx" if len(word_protocols) == 1 else f"protocol_{index:02d}.docx"
                    destination = staged / "09_detection_results"
                    destination.mkdir(exist_ok=True)
                    shutil.copy2(report, destination / name)
                write_record(staged / "manifest.json", export_manifest(staged, session, source, stale, cancel))
                check_cancelled(cancel)
                staged.rename(export)
            return export

        def success(path):
            self.append_log(f"[ЭКСПОРТ] ✓ Файлы сохранены: {path}")
            open_system_folder(str(path))
            if after:
                after()
            elif not self._close_after_worker:
                QMessageBox.information(self, "Экспорт завершён", f"Файлы сохранены в:\n{path}")

        return self._start_job('export', 'Экспорт', operation, success)

    # --------------------------------------------------------------------------
    # Навигация по источникам и таблице файлов
    # --------------------------------------------------------------------------
    def _set_source_combo_by_key(self, key: str):
        self.selected_source = key
        for i in range(self.source_select.count()):
            if self.source_select.itemData(i) == key:
                self.source_select.blockSignals(True)
                self.source_select.setCurrentIndex(i)
                self.source_select.blockSignals(False)
                break

    def _on_source_combo_changed(self, idx: int):
        key = self.source_select.itemData(idx)
        if not key:
            return
        self._remember_view()
        self._remember_decoder_frame()
        self.selected_source = key
        self.selected_index = 0
        self.viewport.clear_defect_highlight()
        self._update_controls_lock()
        self.refresh_file_list()
        self._restore_source_row(self._decoder_index if key == 'decoder' else 0)
        if key == 'decoder' and self.raw_frames:
            self._activate_decoder_frame(self.selected_index)
        self._load_defects_for_selected_file()
        self.render_viewport()
        self.save_session_state()

    def _on_table_row_clicked(self, row: int, _col: int):
        self._remember_view()
        if self.selected_source == 'decoder' and row != self.selected_index:
            self._remember_decoder_frame()
            self._activate_decoder_frame(row)
        self.image_table.selectRow(row)
        self.selected_index = row
        self.viewport.clear_defect_highlight()
        self._load_defects_for_selected_file(notify=True)
        self.render_viewport()
        self.save_session_state()

    def _on_defect_row_clicked(self, row: int, _col: int):
        if 0 <= row < len(self.current_detections):
            x1, y1, x2, y2 = self.current_detections[row]['bbox']
            self.viewport.highlight_defect_box(x1, y1, x2, y2)

    def _update_review_buttons(self):
        available = self.active_worker is None and self.selected_source == 'results'
        self.review_button.setEnabled(available and 0 <= self.defect_table.currentRow() < len(self.current_detections))
        self.next_mark_button.setEnabled(available and self.image_table.rowCount() > 0)

    def _next_mark(self):
        if self.selected_source != 'results' or self.active_worker is not None:
            return
        first = self.defect_table.currentRow() + 1
        if first < len(self.current_detections):
            self.defect_table.selectRow(first)
            self._on_defect_row_clicked(first, 0)
            return
        for row in range(self.selected_index + 1, self.image_table.rowCount()):
            report = (Path(DIR_DETECTION) / self.image_table.item(row, 0).text()).with_suffix('.json')
            try:
                if not read_detections(report)[1]:
                    continue
            except (OSError, ValueError, TypeError, OverflowError):
                continue
            self._on_table_row_clicked(row, 0)
            self.defect_table.selectRow(0)
            self._on_defect_row_clicked(0, 0)
            return
        self.status_bar.showMessage("Больше отметок в текущем списке нет", 4000)

    def _edit_mark_review(self):
        row = self.defect_table.currentRow()
        path = self._get_selected_file_path()
        if self.active_worker is not None or self.selected_source != 'results' or not path or not 0 <= row < len(self.current_detections):
            return
        mark = self.current_detections[row]
        dialog = QDialog(self)
        dialog.setWindowTitle("Решение по отметке")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f"{mark['class_name']} · {mark['confidence']:.1%}"))
        status = ThemeComboBox()
        status.addItems(REVIEW_STATUSES)
        status.setCurrentText(mark['status'])
        layout.addWidget(status)
        comment = QPlainTextEdit(mark.get('comment', ''))
        comment.setPlaceholderText("Комментарий (до 500 символов)")
        layout.addWidget(comment)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.Accepted:
            try:
                self._save_mark_review(row, status.currentText(), comment.toPlainText().strip())
            except (OSError, ValueError) as exc:
                self._show_failure("Проверка отметки", str(exc))

    def _save_mark_review(self, row, status, comment):
        if status not in REVIEW_STATUSES or len(comment) > 500:
            raise ValueError("Укажите корректный статус и комментарий до 500 символов.")
        selected = self._get_selected_file_path()
        if self.active_worker is not None or self.selected_source != 'results' or not selected:
            raise ValueError("Откройте результат детекции.")
        report = Path(selected).with_suffix('.json')
        key = review_key(report)
        if key != self._selected_review_key or not 0 <= row < len(self.current_detections):
            raise ValueError("Результат изменился. Откройте файл повторно.")
        target = Path(DIR_DETECTION) / REVIEW_FILE
        record = read_record(target)
        tile = record.setdefault(key, {"report": report.name, "marks": {}})
        tile["marks"][str(row)] = {"status": status, "comment": comment, "updated_utc": utc_now()}
        write_record(target, record)
        self._load_defects_for_selected_file()
        self.defect_table.selectRow(row)
        self._update_source_counts()

    def _load_defects_for_selected_file(self, notify=False):
        self.current_detections = []
        self._selected_review_key = None
        visible = self.selected_source == 'results'
        self.defect_panel.setVisible(visible)
        if visible:
            path = self._get_selected_file_path()
            if path:
                report = Path(path).with_suffix('.json')
                try:
                    _, self.current_detections = read_detections(report)
                    self._selected_review_key = review_key(report)
                    marks = read_record(Path(DIR_DETECTION) / REVIEW_FILE).get(self._selected_review_key, {}).get("marks", {})
                    for row, mark in enumerate(self.current_detections):
                        decision = marks.get(str(row))
                        if decision:
                            mark.update(status=decision["status"], comment=decision["comment"])
                except (OSError, ValueError, TypeError, OverflowError) as exc:
                    message = f"Не удалось прочитать {report.name}: {exc}"
                    self.append_log(f"[ОШИБКА] {message}")
                    if notify:
                        QMessageBox.warning(self, "Результаты", message)
        self.lbl_defects_title.setText(f"Таблица дефектов · {len(self.current_detections)}")
        self.defect_table.setRowCount(len(self.current_detections))
        for row, detection in enumerate(self.current_detections):
            x1, y1, x2, y2 = detection['bbox']
            values = (str(row + 1), detection['class_name'], f"{detection['confidence']:.1%}",
                      f"{x1}, {y1}", f"{x2 - x1} × {y2 - y1}", detection['status'])
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 5 and detection.get("comment"):
                    item.setToolTip(detection["comment"])
                if column in (0, 2, 3, 4):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.defect_table.setItem(row, column, item)
        self._update_review_buttons()

    def _update_source_counts(self):
        counts = {
            'decoder': len(self.raw_frames),
            'panoramas': _image_count(DIR_DEFECT_PANORAMAS),
            'preview': _image_count(Path(DIR_DEFECT_TILES) / '_preview'),
            'yolo_preview': _image_count(Path(DIR_DEFECT_TILES) / '_yolo_preview'),
            'tiles': _image_count(DIR_DEFECT_TILES),
            'results': _image_count(DIR_DETECTION),
        }

        self.source_select.blockSignals(True)
        for index, (source, label) in enumerate(self.source_items):
            self.source_select.setItemText(index, f"{label} [{counts[source]}]")
        self.source_select.blockSignals(False)

        result_dir = Path(DIR_DETECTION)
        if counts['results']:
            try:
                paths = sorted(result_dir.glob('*.json'))
                key = tuple((path, path.stat().st_mtime_ns) for path in paths)
                if key != self._report_totals_key:
                    self._report_totals_key = key
                    self._report_total = None
                    if len(paths) == counts['results']:
                        self._report_total = sum(len(read_detections(path)[1]) for path in paths)
            except (OSError, ValueError, TypeError, OverflowError):
                self._report_total = None
        else:
            self._report_totals_key = None
            self._report_total = None

        stale_cut = self._cut_outdated
        stale_detect = self._detection_outdated or stale_cut
        report_ready = self._protocol_is_current()
        detection_label = f"{counts['results']} файл."
        if self._report_total is not None:
            detection_label += f" / {self._report_total} отм."
        stages = {
            'prepare': (counts['decoder'] or counts['panoramas'], False,
                        f"{len(self._input_files)} файл. / {counts['decoder']} кадр. / {counts['panoramas']} пан."),
            'cut': (counts['tiles'], stale_cut, f"{counts['tiles']} тайлов"),
            'detect': (counts['results'], stale_detect, detection_label),
            'report': (report_ready, stale_detect, "Протокол готов"),
        }
        for stage, (button, name) in self.step_buttons.items():
            available, stale, label = stages[stage]
            state, status = 'pending', "Ожидание"
            if self._busy_stage == stage:
                state, status = 'active', "В процессе"
            elif available:
                state, status = ('pending', "Обновить") if stale else ('ready', label)
            if button.property("stepState") != state:
                button.setProperty("stepState", state)
                button.style().unpolish(button)
                button.style().polish(button)
            button.setText(f"{name}  ·  {status}")
            button.setToolTip(f"{name} · {status}")
            button.setEnabled(bool(available) and (stage != 'report' or not stale))
        can_report = bool(counts['results']) and not stale_detect and self.active_worker is None
        self.action_protocol.setEnabled(can_report)

    def _get_source_folder(self) -> str | None:
        mapping = {
            'panoramas': DIR_DEFECT_PANORAMAS,
            'tiles': DIR_DEFECT_TILES,
            'preview': os.path.join(DIR_DEFECT_TILES, '_preview'),
            'yolo_preview': os.path.join(DIR_DEFECT_TILES, '_yolo_preview'),
            'results': DIR_DETECTION,
        }
        return mapping.get(self.selected_source)

    def _get_selected_file_path(self) -> str | None:
        folder = self._get_source_folder()
        item = self.image_table.item(self.selected_index, 0)
        if folder and item is not None:
            return os.path.join(folder, item.text())
        return None

    def refresh_file_list(self):
        self._update_source_counts()
        rows = []
        if self.selected_source == 'decoder':
            base = self.current_file_name or "SCAN"
            for i, arr in enumerate(self.raw_frames):
                h, w = arr.shape[:2]
                rows.append((f"{base} [#{i + 1:02d}]", f"{w}×{h}"))
        else:
            folder = self._get_source_folder()
            if folder:
                for path in image_paths(folder):
                    try:
                        with PILImage.open(path) as im:
                            w, h = im.size
                        sz = f"{w}×{h}"
                    except Exception:
                        sz = "—"
                    rows.append((path.name, sz))

        self.image_table.setRowCount(len(rows))
        for r_idx, (name_str, size_str) in enumerate(rows):
            item_name = QTableWidgetItem(name_str)
            item_name.setToolTip(name_str)
            if self.selected_source == 'decoder':
                plane = self.raw_frames[r_idx]
                h, w = plane.shape[:2]
                patch = plane[::max(1, h // 32), ::max(1, w // 160)]
                thumb = cv2.normalize(patch, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                image = QImage(thumb.data, thumb.shape[1], thumb.shape[0], thumb.strides[0], QImage.Format_Grayscale8)
                item_name.setIcon(QIcon(QPixmap.fromImage(image.copy())))
            item_size = QTableWidgetItem(size_str)
            item_size.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.image_table.setItem(r_idx, 0, item_name)
            self.image_table.setItem(r_idx, 1, item_size)

        if rows and 0 <= self.selected_index < len(rows):
            self.image_table.selectRow(self.selected_index)

        self._load_defects_for_selected_file()

    # --------------------------------------------------------------------------
    # Отрисовка центрального холста (Разделение 16-бит Декодера и 8-бит PNG)
    # --------------------------------------------------------------------------
    def _view_context(self):
        if self.selected_source == 'decoder':
            name = f"{self.current_file_path or self.current_file_name or 'frame'}#{self.selected_index}"
            orientation = (self.rotation_deg, self.flip_h, self.flip_v)
        else:
            path = self._get_selected_file_path()
            name = Path(path).name if path else ""
            orientation = (0, False, False)
        return (self.selected_source, name), orientation

    def _remember_view(self):
        if self._displayed_view is None or not self.viewport.has_image:
            return
        (source, name), orientation = self._displayed_view
        view = self.viewport
        scene = view.sceneRect()
        center = view.mapToScene(view.viewport().rect().center())
        x, y = orient_point(center.x() / scene.width(), center.y() / scene.height(), orientation, inverse=True)
        self._source_selections[source] = name
        self._view_positions.setdefault(source, {})[name] = {
            "x": x, "y": y, "scale": view.transform().m11(),
            "mode": view.zoom_mode, "preset": view._preset,
        }

    def _restore_source_row(self, fallback=0):
        saved = self._source_selections.get(self.selected_source)
        count = self.image_table.rowCount()
        row = max(0, min(count - 1, fallback))
        if saved and self.selected_source == 'decoder':
            source, _, index = str(saved).rpartition('#')
            if source == (self.current_file_path or self.current_file_name or 'frame') and index.isdecimal():
                row = min(int(index), max(0, count - 1))
        elif saved:
            for i in range(count):
                if self.image_table.item(i, 0).text() == saved:
                    row = i
                    break
        self.selected_index = row
        if count:
            self.image_table.selectRow(row)

    def _restore_view(self, saved, orientation):
        if not saved:
            return
        try:
            x, y, scale = (float(saved[field]) for field in ("x", "y", "scale"))
            if not all(map(math.isfinite, (x, y, scale))) or not 0 < scale <= 10000:
                return
            view = self.viewport
            if saved["mode"] == 'custom':
                view.zoom_mode = 'custom'
                view.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
                view.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
                anchor = view.transformationAnchor()
                view.setTransformationAnchor(QGraphicsView.NoAnchor)
                view.setTransform(QTransform.fromScale(scale, scale))
                view.setTransformationAnchor(anchor)
                view._update_smoothing_by_zoom()
            else:
                view.set_zoom_mode(saved["preset"])
            x, y = orient_point(x, y, orientation)
            scene = view.sceneRect()
            center = QPointF(x * scene.width(), y * scene.height())
            view.centerOn(center)
            displayed, mode = self._displayed_view, view.zoom_mode

            def settle_center():
                # Scrollbar visibility can still change the viewport size after this render.
                if view.has_image and self._displayed_view == displayed and view.zoom_mode == mode:
                    view.centerOn(center)

            QTimer.singleShot(0, view, settle_center)
        except (KeyError, TypeError, ValueError, OverflowError):
            return

    def render_viewport(self, preserve_view: bool = False):
        context = self._view_context()
        same_view = context == self._displayed_view
        restore = not preserve_view or not same_view
        if restore and same_view:
            self._remember_view()
        if self._displayed_view and context[0] == self._displayed_view[0] and not same_view:
            self._remember_view()
        key, orientation = context
        views = self._view_positions.get(key[0], {})
        saved = views.get(key[1], {}) if restore and isinstance(views, dict) else {}
        if restore:
            preset = saved.get('preset', self.viewport._preset) if isinstance(saved, dict) else self.viewport._preset
            if preset in ('fit_both', 'fit_height', 'fit_width', '1:1'):
                self.viewport._preset = preset
            self.viewport.native_detail = self.viewport._preset == '1:1' or (isinstance(saved, dict) and saved.get('mode') == 'custom')
        self.viewport_meta.setToolTip("")
        title_str = "Снимок"
        meta_str = ""
        disp_arr = None
        source_size = None
        self.lbl_status_levels.setText("Уровни —")
        self.lbl_status_cursor.setText("Курсор —")

        try:
            if self.selected_source == 'decoder':
                if 0 <= self.selected_index < len(self.raw_frames):
                    raw_full = self.raw_frames[self.selected_index]
                    orig_h, orig_w = raw_full.shape[:2]
                    plane, signal_range = self._measurement_frame()
                    preview_raw = plane if self.viewport.native_detail else self._get_measurement_preview()

                    # Обновляем 16-битную гистограмму (с кэшированием бинов по кадру)
                    self.hist_widget.set_histogram_data(
                        plane,
                        invert=False,
                        black_pct=self.black_pct,
                        white_pct=self.white_pct,
                        log_scale=self.hist_log_scale,
                        cache_key=('decoder', self._measurement_cache[0]),
                    )

                    # Вычисляем 16-битные пороги для индикации в интерфейсе (как в DISOFT 3.0.5)
                    mn, mx = signal_range
                    span = mx - mn
                    low_16 = math.floor(float(np.float32(mn + span * (self.black_pct / 100.0))))
                    high_16 = math.ceil(float(np.float32(mn + span * (self.white_pct / 100.0))))
                    self.lbl_hist_range.setText(f"[{low_16} - {high_16}]")
                    self.lbl_status_levels.setText(f"Уровни ({raw_full.dtype.itemsize * 8} бит): [{low_16} - {high_16}] (Полный: {mn}..{mx})")
                    self.lbl_black_val.setText(str(low_16))
                    self.lbl_white_val.setText(str(high_16))

                    request = self._correction_request()
                    key = self._preview_key(request)
                    if self._preview_display is not None and self._preview_display[0] == key:
                        disp_arr = self._preview_display[1]
                    else:
                        disp_arr = self._correct_preview(preview_raw, signal_range, *request)

                    source_size = QSize(orig_h, orig_w) if self.rotation_deg % 180 else QSize(orig_w, orig_h)
                    clahe_str = f"{self.clip_limit:.1f}" if self.use_clahe else "Выкл"
                    flt_str = f"F{self.detail_filter_mode}" if self.detail_filter_mode > 0 else "Выкл"
                    title_str = f"ДЕКОДЕР ({raw_full.dtype.itemsize * 8}-бит) #{self.selected_index + 1:02d} — {self.current_file_name}"
                    meta_str = (
                        f"Оригинал: {orig_w}×{orig_h} px ({raw_full.dtype})  |  "
                        f"Уровни: [{low_16} - {high_16}]  |  "
                        f"Гамма: {self.gamma_pct}%  |  "
                        f"CLAHE: {clahe_str}  |  "
                        f"Фильтр: {flt_str}"
                    )
                else:
                    self.hist_widget.set_histogram_data(None, True, 0, 100, True)
            else:
                # Во всех остальных вкладках (включая '2. Панорамы') читаем реальный файл с диска
                fpath = self._get_selected_file_path()
                if fpath and os.path.exists(fpath):
                    fname = os.path.basename(fpath)
                    img = _imread_unicode(fpath, cv2.IMREAD_COLOR)
                    if img is not None:
                        h, w = img.shape[:2]
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        self.hist_widget.set_histogram_data(gray, False, 0, 100, self.hist_log_scale,
                                                            ('disk', fpath, os.stat(fpath).st_mtime_ns))
                        mn, mx = self.hist_widget.min_val, self.hist_widget.max_val
                        self.lbl_hist_range.setText(f"[{mn} - {mx}]")
                        self.lbl_status_levels.setText(f"Диапазон яркости · 8 бит: {mn}…{mx}")
                        self.lbl_black_val.setText("—")
                        self.lbl_white_val.setText("—")
                        MAX_PREVIEW_W, MAX_PREVIEW_H = 16000, 4000
                        if not self.viewport.native_detail and (w > MAX_PREVIEW_W or h > MAX_PREVIEW_H):
                            scale = min(MAX_PREVIEW_W / w, MAX_PREVIEW_H / h)
                            disp_arr = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
                        else:
                            disp_arr = img

                        source_size = QSize(w, h)

                        if self.selected_source == 'panoramas':
                            dirty_tag = (
                                " · сохранённый PNG. В декодере есть несохранённые правки"
                                if self.panoramas_dirty
                                else " [Готовый 8-бит PNG на диске]"
                            )
                            title_str = f"ПАНОРАМА: {fname}{dirty_tag}"
                        else:
                            title_str = fname

                        meta_str = f"{w} × {h} пкс · 8 бит"
                        self.viewport_meta.setToolTip(fpath)
                    else:
                        raise ValueError(f"Не удалось прочитать {fname}")
        except Exception as ex:
            meta_str = f"Не удалось показать изображение: {ex}"
            self.append_log(f"[ОШИБКА] {meta_str}")

        self.viewport_title.setText(title_str)
        self.viewport_meta.setText(meta_str)
        self.viewport_meta.setVisible(bool(meta_str))

        self._sync_level_editors()
        row_count = self.image_table.rowCount()
        name = self.current_file_name if self.selected_source == 'decoder' else self._get_selected_file_path()
        name = os.path.basename(name) if name else "Снимок не открыт"
        self.file_caption.setText(self.file_caption.fontMetrics().elidedText(name, Qt.ElideMiddle, 205))
        self.file_caption.setToolTip(name)
        self.frame_caption.setText(f"{self.selected_index + 1:02d} / {row_count:02d}" if row_count else "— / —")
        self.frame_prev.setEnabled(0 < self.selected_index < row_count)
        self.frame_next.setEnabled(self.selected_index + 1 < row_count)
        if disp_arr is not None:
            # Compact independent buffer; the overview must never pin the full panorama.
            h, w = disp_arr.shape[:2]
            sample = disp_arr[::max(1, h // 160), ::max(1, w // 3072)]
            sample = np.ascontiguousarray(sample)
            fmt = QImage.Format_Grayscale8 if sample.ndim == 2 else QImage.Format_BGR888
            mini = QImage(sample.data, sample.shape[1], sample.shape[0], sample.strides[0], fmt)
            self.overview.set_image(mini.copy())
        else:
            self.overview.set_image(QImage())
        if disp_arr is not None:
            self.viewport.set_image_from_numpy(disp_arr, preserve_view=preserve_view and same_view, source_size=source_size)
            self._displayed_view = context
            if restore and isinstance(saved, dict):
                self._restore_view(saved, orientation)
        else:
            self.hist_widget.set_histogram_data(None, False, 0, 100, self.hist_log_scale)
            self.lbl_hist_range.setText("—")
            self.viewport.clear_image()
            self._displayed_view = None

    # --------------------------------------------------------------------------
    # Обработчики ползунков и фильтров коррекции
    # --------------------------------------------------------------------------
    def _sync_level_editors(self):
        for slider, editor, divisor in self.level_editors:
            editor.blockSignals(True)
            editor.setValue(slider.value() / divisor)
            editor.blockSignals(False)

    def _update_controls_lock(self):
        can_save = bool(self.raw_frames) and self.active_worker is None
        editable = self.selected_source == 'decoder' and can_save
        for button in (self.btn_save, self.action_save):
            button.setEnabled(editable and 0 <= self.selected_index < len(self.raw_frames))
        self.action_save_all.setEnabled(can_save)
        for ctrl in (
            self.cb_invert, self.cb_clahe, self.cb_flip_h, self.cb_flip_v,
            self.cb_dead_pixels, self.cb_hl_black, self.cb_hl_white,
            self.sl_gamma, self.sl_clip, self.sl_black, self.sl_white,
            self.btn_auto_black, self.btn_auto_white, self.btn_auto_both,
            self.btn_rot_90, self.btn_rot_ccw, self.btn_reset_corr, self.btn_raw_view,
            self.combo_detail_filter, self.combo_lut, self.btn_roi_mode
        ):
            ctrl.setEnabled(editable)

        for _, editor, _ in self.level_editors:
            editor.setEnabled(editable)

        if not editable and self.btn_roi_mode.isChecked():
            self.btn_roi_mode.setChecked(False)

        if editable:
            self.lbl_corr_mode.setText("Коррекция исходного кадра")
            self.lbl_corr_mode.setObjectName("lbl_corr_mode_decoder")
        elif self.selected_source == 'panoramas':
            self.lbl_corr_mode.setText("Сохранённая панорама · 8 бит")
            self.lbl_corr_mode.setObjectName("lbl_corr_mode_panoramas")
        else:
            self.lbl_corr_mode.setText("Просмотр" if self.selected_source != "decoder" else "Откройте исходный снимок")
            self.lbl_corr_mode.setObjectName("lbl_corr_mode_readonly")
        self.lbl_corr_mode.style().unpolish(self.lbl_corr_mode)
        self.lbl_corr_mode.style().polish(self.lbl_corr_mode)

    def show_raw_unfiltered(self):
        """Показывает чистый сырой 16-битный снимок без инверсии, CLAHE, гаммы и подрезки уровней."""
        if not self.btn_raw_view.isEnabled():
            return
        self.is_restoring = True
        try:
            self.invert = False
            self.use_clahe = False
            self.gamma_pct = 100
            self.black_pct = 0.0
            self.white_pct = 100.0
            self.dead_pixel_filter = False
            self.detail_filter_mode = 0
            self.lut_mode = 0
            self.highlight_black = False
            self.highlight_white = False

            self.cb_invert.setChecked(False)
            self.cb_clahe.setChecked(False)
            self.cb_dead_pixels.setChecked(False)
            self.cb_hl_black.setChecked(False)
            self.cb_hl_white.setChecked(False)
            self.combo_detail_filter.setCurrentIndex(0)
            self.combo_lut.setCurrentIndex(0)
            self.sl_gamma.setValue(100)
            self.sl_black.setValue(0)
            self.sl_white.setValue(1000)
            self.lbl_gamma_val.setText("100%")
        finally:
            self.is_restoring = False

        self.panoramas_dirty = True
        self._render_debounce_timer.stop()
        self._refresh_after_correction()
        self._autosave_debounce_timer.start()

    def reset_filters(self):
        """Сбрасывает фильтры к стандартным настройкам расшифровки рентгенограммы."""
        if not self.btn_reset_corr.isEnabled():
            return
        self.is_restoring = True
        try:
            self.invert = True
            self.use_clahe = True
            self.flip_h = False
            self.flip_v = False
            self.rotation_deg = 0
            self.gamma_pct = 100
            self.clip_limit = 3.0
            self.black_pct = 0.0
            self.white_pct = 100.0
            self.dead_pixel_filter = False
            self.detail_filter_mode = 0
            self.lut_mode = 0
            self.highlight_black = False
            self.highlight_white = False

            self.cb_invert.setChecked(True)
            self.cb_clahe.setChecked(True)
            self.cb_flip_h.setChecked(False)
            self.cb_flip_v.setChecked(False)
            self.cb_dead_pixels.setChecked(False)
            self.cb_hl_black.setChecked(False)
            self.cb_hl_white.setChecked(False)
            self.combo_detail_filter.setCurrentIndex(0)
            self.combo_lut.setCurrentIndex(0)

            self.sl_gamma.setValue(100)
            self.sl_clip.setValue(30)
            self.sl_black.setValue(0)
            self.sl_white.setValue(1000)
            self.lbl_rot.setText("0°")
            self.lbl_gamma_val.setText("100%")
            self.lbl_clip_val.setText("3.0")
        finally:
            self.is_restoring = False

        self.panoramas_dirty = True
        self._render_debounce_timer.stop()
        self.render_viewport(preserve_view=False)
        self._update_source_counts()
        self._autosave_debounce_timer.start()

    def _on_histogram_scale(self, checked):
        if not self.is_restoring:
            self.hist_log_scale = checked
            self.hist_widget.update_markers(self.hist_widget.black_pct, self.hist_widget.white_pct, checked)
            self._autosave_debounce_timer.start()

    def _on_param_change(self, _=None):
        if self.is_restoring:
            return

        new_invert = self.cb_invert.isChecked()
        new_clahe = self.cb_clahe.isChecked()
        new_flip_h = self.cb_flip_h.isChecked()
        new_flip_v = self.cb_flip_v.isChecked()
        geometry_changed = (new_flip_h, new_flip_v) != (self.flip_h, self.flip_v)
        new_dead_pixels = self.cb_dead_pixels.isChecked()
        new_detail_mode = self.combo_detail_filter.currentIndex()

        self.highlight_black = self.cb_hl_black.isChecked()
        self.highlight_white = self.cb_hl_white.isChecked()
        self.hist_log_scale = self.cb_hist_log.isChecked()
        self.lut_mode = self.combo_lut.currentIndex()

        # Контроль непересечения ползунков уровня чёрного и белого
        b_val = self.sl_black.value() / 10.0
        w_val = self.sl_white.value() / 10.0
        if b_val >= w_val - 1.0:
            if self.sender() is self.sl_black:
                b_val = max(0.0, w_val - 1.0)
                self.sl_black.blockSignals(True)
                self.sl_black.setValue(int(round(b_val * 10)))
                self.sl_black.blockSignals(False)
            else:
                w_val = min(100.0, b_val + 1.0)
                self.sl_white.blockSignals(True)
                self.sl_white.setValue(int(round(w_val * 10)))
                self.sl_white.blockSignals(False)

        new_black_pct = round(b_val, 1)
        new_white_pct = round(w_val, 1)

        raw_g = self.sl_gamma.value()
        new_gamma_pct = int(round(raw_g / 5.0) * 5)
        new_clip_limit = round(self.sl_clip.value() / 10.0, 1)

        # Отмечаем панорамы устаревшими только если изменились параметры сохранения (не экранный LUT/клиппинг)
        if (
            new_invert != self.invert
            or new_clahe != self.use_clahe
            or new_flip_h != self.flip_h
            or new_flip_v != self.flip_v
            or new_dead_pixels != self.dead_pixel_filter
            or new_detail_mode != self.detail_filter_mode
            or new_black_pct != self.black_pct
            or new_white_pct != self.white_pct
            or new_gamma_pct != self.gamma_pct
            or new_clip_limit != self.clip_limit
        ):
            self.panoramas_dirty = True

        self.invert = new_invert
        self.use_clahe = new_clahe
        self.flip_h = new_flip_h
        self.flip_v = new_flip_v
        self.dead_pixel_filter = new_dead_pixels
        self.detail_filter_mode = new_detail_mode
        self.black_pct = new_black_pct
        self.white_pct = new_white_pct
        self.gamma_pct = new_gamma_pct
        self.clip_limit = new_clip_limit

        self.lbl_gamma_val.setText(f"{self.gamma_pct}%")
        self.lbl_clip_val.setText(f"{self.clip_limit:.1f}")

        # Мгновенная обратная связь на гистограмме и подписях порогов
        mn, mx = int(self.hist_widget.min_val), int(self.hist_widget.max_val)
        span = mx - mn
        low_16 = math.floor(float(np.float32(mn + span * (self.black_pct / 100.0))))
        high_16 = math.ceil(float(np.float32(mn + span * (self.white_pct / 100.0))))
        self.lbl_hist_range.setText(f"[{low_16} - {high_16}]")
        self.lbl_black_val.setText(str(low_16))
        self.lbl_white_val.setText(str(high_16))
        self.hist_widget.update_markers(self.black_pct, self.white_pct, self.hist_log_scale)

        # Сглаженный рендер для плавного перетаскивания ползунков и отложенный автосейв
        if isinstance(self.sender(), QSlider):
            self._render_debounce_timer.start()
        else:
            self._render_debounce_timer.stop()
            self.render_viewport(preserve_view=not geometry_changed)
            self._update_source_counts()
        self._autosave_debounce_timer.start()

    def _toggle_invert(self):
        if not self.cb_invert.isEnabled():
            return
        self.cb_invert.setChecked(not self.cb_invert.isChecked())

    def _toggle_flip_h(self):
        if not self.cb_flip_h.isEnabled():
            return
        self.cb_flip_h.setChecked(not self.cb_flip_h.isChecked())

    def _toggle_flip_v(self):
        if not self.cb_flip_v.isEnabled():
            return
        self.cb_flip_v.setChecked(not self.cb_flip_v.isChecked())

    def _rotate_90_cw(self):
        if not self.btn_rot_90.isEnabled():
            return
        self.rotation_deg = (self.rotation_deg + 90) % 360
        self.lbl_rot.setText(f"{self.rotation_deg}°")
        self.panoramas_dirty = True
        self.render_viewport(preserve_view=False)
        self._update_source_counts()
        self.save_session_state()

    def _rotate_90_ccw(self):
        if not self.btn_rot_ccw.isEnabled():
            return
        self.rotation_deg = (self.rotation_deg - 90) % 360
        self.lbl_rot.setText(f"{self.rotation_deg}°")
        self.panoramas_dirty = True
        self.render_viewport(preserve_view=False)
        self._update_source_counts()
        self.save_session_state()

    # --------------------------------------------------------------------------
    # Запуск фоновых задач (Нарезка и Детекция)
    # --------------------------------------------------------------------------
    def _set_busy(self, busy):
        self.btn_open.setEnabled(not busy)
        self.btn_add_inputs.setEnabled(not busy)
        self.action_open.setEnabled(not busy)
        self.action_folder.setEnabled(not busy)
        self.input_select.setEnabled(not busy and bool(self._input_files))
        self.btn_cut.setEnabled(not busy)
        self.action_review_cuts.setEnabled(not busy)
        self.btn_detect.setEnabled(not busy)
        self.stop_toolbar_action.setVisible(busy)
        self.btn_stop.setEnabled(busy)
        self.action_export.setEnabled(not busy)
        self._update_review_buttons()
        self.action_digit_weights.setEnabled(not busy)
        self.action_defect_weights.setEnabled(not busy)
        self.progress_bar.setVisible(busy)
        self.progress_lbl.setVisible(busy)
        if not self.btn_log_toggle.isChecked():
            self.log_container.setMaximumHeight(self.log_container.layout().sizeHint().height())
        if not busy:
            self.progress_lbl.clear()
        self._update_controls_lock()
        self._update_source_counts()

    def _show_failure(self, title, message, notify=True):
        self.append_log(f"[ОШИБКА] {title}: {message}")
        if notify:
            QMessageBox.warning(self, title, message)

    def _on_worker_progress(self, cur, tot, text):
        if self.active_worker is None:
            return
        self.progress_bar.setRange(0, tot if tot > 0 else 0)
        self.progress_bar.setValue(cur)
        self.progress_lbl.setText(text)

    def _start_job(self, stage, text, operation, on_success, notify=True, on_failure=None):
        if self.active_worker is not None:
            return False
        worker = JobWorker(operation, threading.Event())
        return self._start_worker(stage, text, worker, on_success, notify, on_failure)

    def _start_worker(self, stage, text, worker, on_success, notify=True, on_failure=None):
        self.active_worker = worker
        self.cancel_event = worker.cancel_event
        self._job_context = (text, on_success, notify, on_failure)
        self._busy_stage = stage
        self.progress_bar.setRange(0, 0)
        self.progress_lbl.setText(text)
        self._set_busy(True)
        worker.log_signal.connect(self.append_log)
        worker.progress_signal.connect(self._on_worker_progress)
        worker.finished.connect(self._finish_worker)
        worker.start()
        return True

    def _finish_worker(self):
        worker = self.active_worker
        text, on_success, notify, on_failure = self._job_context
        self.active_worker = None
        self._job_context = None
        self._busy_stage = None
        self._set_busy(False)
        try:
            if worker.cancelled:
                self.append_log(f"[СИСТЕМА] {text}: отменено")
                if on_failure:
                    on_failure()
            elif worker.error:
                self._show_failure(text, worker.error, notify and not self._close_after_worker)
                if on_failure:
                    on_failure()
            else:
                on_success(worker.result)
        finally:
            worker.deleteLater()
            self._update_source_counts()
        if self._close_after_worker and self.active_worker is None:
            self._close_after_worker = False
            QTimer.singleShot(0, self.close)

    def start_cutting(self):
        if self.active_worker is not None:
            return
        model = _find_digit_model()
        if not model:
            self._show_failure("Нарезка", "Не найдена модель меток. Импортируйте веса .pt через меню «Файл».")
            return
        panoramas = image_paths(DIR_DEFECT_PANORAMAS)
        if not panoramas and self.raw_frames:
            self.save_to_workspace(after=self.start_cutting)
            return
        if not panoramas:
            self._show_failure("Нарезка", "Сначала откройте снимок и сохраните панорамы.")
            return
        if self.panoramas_dirty:
            self.append_log("[НАРЕЗКА] Используются сохранённые панорамы. Правки декодера ещё не сохранены.")
        self.append_log("[НАРЕЗКА] Подготовка YOLO и EasyOCR")
        worker = TilerWorker(model, DIR_DEFECT_PANORAMAS, DIR_DEFECT_TILES, threading.Event())

        def success(count):
            self._cut_outdated = False
            self._detection_outdated = bool(image_paths(DIR_DETECTION))
            self.append_log(f"[НАРЕЗКА] ✓ Создано тайлов: {count}")
            if not count:
                self.append_log("[НАРЕЗКА] Проверьте границы через меню «Обработка».")
            if self.selected_source != 'preview' or image_paths(Path(DIR_DEFECT_TILES) / "_preview"):
                self._navigate_source('preview')
            self.save_session_state()

        self._start_worker('cut', 'Загрузка YOLO и EasyOCR', worker, success)

    def _review_cuts(self, pending=()):
        if self.active_worker is not None:
            return
        target = Path(DIR_DEFECT_TILES)
        try:
            records = read_record(target / CUT_FILE).get("panoramas", {})
            if not records or self._cut_outdated:
                raise ValueError("Выполните автоматическую нарезку актуальных панорам.")
            if pending:
                records = {name: records[name] for name in pending}
            preferred = pending[0] if pending else None
            selected = self._get_selected_file_path()
            if preferred is None and selected and self.selected_source == 'preview':
                stem = Path(selected).stem.removesuffix('_preview')
                preferred = next((name for name, data in records.items() if data.get("base") == stem), None)
            if preferred is None:
                preferred = next(iter(records))
            dialog = CutReviewDialog(records, preferred, target / "_meta", DigitBasedTiler.MIN_TILE_WIDTH,
                                     self, panorama_dir=DIR_DEFECT_PANORAMAS, detection_pending=len(pending))
            if dialog.exec() == QDialog.Accepted:
                self._apply_cut_review(*dialog.change, after=self.start_detection if pending else None)
            elif pending:
                self.status_bar.showMessage("Поиск дефектов отменён на этапе проверки нарезки", 5000)
        except (OSError, ValueError) as exc:
            self._show_failure("Контроль нарезки", str(exc))

    def _apply_cut_review(self, name, cuts, reason, *, after=None):
        target = Path(DIR_DEFECT_TILES)
        panorama_dir = Path(DIR_DEFECT_PANORAMAS)
        if not reason.strip() or len(reason) > 500:
            raise ValueError("Укажите причину от 1 до 500 символов.")
        if self.active_worker is not None or self._cut_outdated:
            return False

        def operation(progress, log, cancel):
            metadata = read_record(target / CUT_FILE)
            record = metadata["panoramas"][name]
            existing = record.get("cuts_px", [])
            edit = cuts != existing
            if edit:
                width, height = record["size"]
                validate_boundaries(width, cuts, DigitBasedTiler.MIN_TILE_WIDTH)
            entry = {"time_utc": utc_now(), "reason": reason.strip(), "before_px": existing, "after_px": cuts}
            record["reviews"].append(entry)
            if not edit:
                check_cancelled(cancel)
                write_record(target / CUT_FILE, metadata)
                return False
            path = panorama_dir / name
            if Path(name).name != name or file_identity(path) != record.get("panorama"):
                raise ValueError("Панорама изменилась. Запустите нарезку повторно.")
            image = _imread_unicode(str(path), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (height, width):
                raise ValueError("Не удалось прочитать исходную панораму.")
            progress(0, 1, "Пересборка тайлов")
            with TemporaryDirectory(prefix='.cut-edit-', dir=target.parent) as tmp:
                staged = Path(tmp) / "files"
                shutil.copytree(target, staged)
                for tile in record["tiles"]:
                    name_on_disk = Path(tile["file"]).name
                    (staged / name_on_disk).unlink(missing_ok=True)
                engine = DigitBasedTiler(output_dir=staged, log_callback=log, cancel_event=cancel)
                ranges = record["ranges_mm"] if len(cuts) == len(existing) else []
                tiles = engine._save_tiles(image, cuts, record["base"], ranges)
                if len(tiles) != len(cuts) + 1:
                    raise ValueError("Не удалось записать все исправленные тайлы.")
                markers = [dict(marker, value=marker["number"]) for marker in record["markers"]]
                engine._save_preview(image, markers, cuts, record["base"])
                record.update(cuts_px=cuts, ranges_mm=ranges, tiles=tiles)
                # Persist invalidation with the edited tiles in the same transaction.
                metadata["last_edit_utc"] = utc_now()
                metadata["revision"] = uuid4().hex
                write_record(staged / CUT_FILE, metadata)
                check_cancelled(cancel)
                publish_directory(staged, target)
            return True

        def success(edited):
            if edited:
                self._detection_outdated = bool(_image_count(DIR_DETECTION))
                self.refresh_file_list()
                self.render_viewport()
            self.append_log(f"[НАРЕЗКА] Проверка сохранена · {name}")
            self.save_session_state()
            if after is not None and not self._close_after_worker and not self.cancel_event.is_set():
                QTimer.singleShot(0, self, after)

        return self._start_job('cut', 'Сохранение проверки нарезки', operation, success)

    def start_detection(self):
        if self.active_worker is not None:
            return
        model = _find_defect_model()
        if not model:
            self._show_failure("Детекция", "Не найдена модель дефектов. Импортируйте веса .pt через меню «Файл».")
            return
        if not image_paths(DIR_DEFECT_TILES) or self._cut_outdated:
            self._show_failure("Детекция", "Сначала выполните нарезку текущих панорам.")
            return
        try:
            records = read_record(Path(DIR_DEFECT_TILES) / CUT_FILE).get("panoramas", {})
        except (OSError, ValueError) as exc:
            self._show_failure("Контроль нарезки", str(exc))
            return
        pending = [name for name, item in records.items() if item.get("warnings") and not item.get("reviews")]
        if pending:
            self.append_log(f"[НАРЕЗКА] Перед поиском дефектов проверьте панорамы с замечаниями: {len(pending)}.")
            self._review_cuts(pending)
            return
        self.append_log("[ДЕТЕКЦИЯ] Подготовка модели YOLO")
        worker = DetectorWorker(model, DIR_DEFECT_TILES, DIR_DETECTION, threading.Event())

        def success(count):
            self._detection_outdated = False
            self.append_log(f"[ДЕТЕКЦИЯ] ✓ Отметок модели: {count}")
            if self.selected_source == 'results':
                self.selected_index = 0
                self.viewport.clear_defect_highlight()
                self.refresh_file_list()
                self.render_viewport()
            else:
                self._navigate_source('results')
            self.save_session_state()

        self._start_worker('detect', 'Загрузка модели дефектов', worker, success)

    def stop_task(self):
        if self.active_worker is not None:
            self.cancel_event.set()
            self.btn_stop.setEnabled(False)
            self.progress_lbl.setText("Ожидание остановки")
            self.append_log("[СИСТЕМА] Запрошена остановка операции")

    def update_models_status_label(self):
        dm = "Метки: готовы" if _find_digit_model() else "Метки: нет весов"
        fm = "Дефекты: готовы" if _find_defect_model() else "Дефекты: нет весов"
        self.lbl_models_status.setText(f"{dm}  ·  {fm}")
        self.lbl_models_status.setToolTip("Наличие файлов весов YOLO")

    # --------------------------------------------------------------------------
    # Перехват закрытия окна (безопасное завершение потоков и управление сессией)
    # --------------------------------------------------------------------------
    def _stop_running_worker_safely(self):
        if self.active_worker is None:
            return True
        if not self._close_after_worker and QMessageBox.question(
            self, "Операция выполняется", "Остановить операцию и перейти к завершению работы?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) == QMessageBox.Yes:
            self._close_after_worker = True
            if self.active_worker is None:
                self._close_after_worker = False
                QTimer.singleShot(0, self.close)
            else:
                self.stop_task()
        return False

    def closeEvent(self, event):
        if self._exported_for_close:
            cleanup_session_data()
            event.accept()
            return
        if not self._stop_running_worker_safely():
            event.ignore()
            return

        self._render_debounce_timer.stop()
        self._autosave_debounce_timer.stop()
        self.autosave_timer.stop()

        has_data = any(
            os.path.exists(d) and len(os.listdir(d)) > 0
            for d in (DIR_DEFECT_PANORAMAS, DIR_DEFECT_TILES, DIR_DETECTION)
        ) or bool(self.raw_frames or self._input_files)

        if not has_data:
            cleanup_session_data()
            event.accept()
            return

        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("Завершение работы")
        msg_box.setIcon(QMessageBox.Warning)
        msg_box.setText("<b>В текущей сессии есть рабочие файлы.</b>")
        msg_box.setInformativeText(
            "Вы можете сохранить сессию для продолжения работы позже, экспортировать результаты на ПК или удалить временные файлы."
        )

        btn_save_session = msg_box.addButton("Сохранить сессию и выйти", QMessageBox.ActionRole)
        btn_export_exit = msg_box.addButton("Экспорт на ПК и Выход", QMessageBox.AcceptRole)
        btn_discard_exit = msg_box.addButton("Удалить сессию и выйти", QMessageBox.DestructiveRole)
        btn_cancel = msg_box.addButton("Отмена", QMessageBox.RejectRole)
        msg_box.setDefaultButton(btn_save_session)

        msg_box.exec()
        clicked = msg_box.clickedButton()

        if clicked == btn_cancel or clicked is None:
            self.autosave_timer.start(60000)
            event.ignore()
        elif clicked == btn_save_session:
            self.save_session_state()
            event.accept()
        elif clicked == btn_discard_exit:
            cleanup_session_data()
            event.accept()
        elif clicked == btn_export_exit:
            event.ignore()
            self.autosave_timer.start(60000)

            def close_after_export():
                self._exported_for_close = True
                QTimer.singleShot(0, self.close)

            self.export_all_to_local_pc(after=close_after_export)


# ==============================================================================
# ЧАСТЬ 8: ТОЧКА ВХОДА
# ==============================================================================
if __name__ in {"__main__", "__mp_main__"}:
    multiprocessing.freeze_support()
    cleanup_old_sessions()
    torch.set_grad_enabled(False)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    app = QApplication(sys.argv)
    app.setApplicationName("WorkerEXP")
    if len(sys.argv) == 4 and sys.argv[1] == "--offline-smoke":
        from release_check import run
        sys.exit(run(sys.modules[__name__], app, sys.argv[2], sys.argv[3]))
    window = WorkerExpMainWindow()
    window.show()
    sys.exit(app.exec())
