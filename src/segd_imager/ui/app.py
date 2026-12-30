"""Desktop interface for bounded, read-only SEG-D inspection."""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from dataclasses import asdict
import hashlib
import json
from math import ceil, floor, log2
import os
from pathlib import Path
import sys
from threading import Event

import numpy as np
from PySide6.QtCore import QEvent, QItemSelectionModel, QObject, QRunnable, QSignalBlocker, QThreadPool, Qt, Signal, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut, QFontDatabase, QFont, QPalette, QColor
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFileDialog, QFrame, QLineEdit, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QTabWidget, QPlainTextEdit,
    QDoubleSpinBox, QMessageBox, QProgressBar, QComboBox, QCheckBox, QSpinBox,
    QGridLayout, QScrollBar, QSlider, QStyle, QToolBar, QToolButton, QSizePolicy,QStackedWidget, QMenuBar,
)

from segd_imager import __version__
from segd_imager.io.segd.reader import (
    Inspection, Record, SegdError, eligible_traces, fingerprint, inspect_file, read_preview, header_hex, natural_key,
)
from segd_imager.io.segd.registry import READER_ALGORITHM_VERSION, capabilities, profile_selections
from segd_imager.ui.waveform import (Waveform, automatic_drawing, prepare_native_display,
                                    prepare_page_gain, prepared_reference)
from segd_imager.ui.overview_frame import (
    capture_viewport, overview_frame_key, prepare_overview_frame, prepare_viewport_frame,
)
from segd_imager.ui.area_selection import AreaSelectionController
from segd_imager.ui.commands import CommandActions
from segd_imager.ui.raw_reference import RawReferenceController
from segd_imager.ui.comparison import ShotComparison
from segd_imager.ui.spectrum import Spectrum
from segd_imager.ui.toolpanels import ShotListTable, ToolPage, ToolWindow, accept_file_drop
from segd_imager.ui.gaintools import GainControls, GainFactorSpinBox
from segd_imager.ui.fk_filter import FKWindow
from segd_imager.ui.fieldfilters import COSINE_DEFAULTS, FilterControls, filter_sampling_error, sampling_intervals
from segd_imager.ui.linearnoisetools import LinearNoiseControls
from segd_imager.ui.imageexport import ImageExportController
from segd_imager.ui.sensorqc import SensorQCWindow
from segd_imager.ui.tracehover import trace_hover_text
from segd_imager.ui.window_caption import WindowCaption, color_native_caption, WINDOWS_CAPTION_COLOR
from segd_imager.render.field_filter import FieldFilter, FilterRecipe, validate_recipe
from segd_imager.ui.gainhelp import GainHelpControls
from segd_imager.ui.gainselection import validate_selection, LABELS as GAIN_LABELS
from segd_imager.render.region_spectrum import RegionSelection
from segd_imager.render.gain import GainParameters
from segd_imager.render.display import (DENSITY_PALETTES, DISPLAY_AMPLITUDE_DECIMALS,
                                      DISPLAY_AMPLITUDE_MAX, DISPLAY_AMPLITUDE_MIN)
from segd_imager.render.preview_limits import ALL_TRACES_PREVIEW_LIMITS, DISPLAY_PREVIEW_LIMITS


_PREVIEW_CACHE_BYTES = 192 * 1024 * 1024
_PREVIEW_CACHE_PAGES = 6
_PREFETCH_SOURCE_BYTES = _PREVIEW_CACHE_BYTES // 3
_TRUNCATED_PREVIEW = f'İlk {DISPLAY_PREVIEW_LIMITS.preview_samples:,} örnek/iz'.replace(',', '.')
_WHEEL_ZOOM_HINT = 'Grafikte tekerlek: istasyon ve zaman · Ctrl+tekerlek: iz · Shift+tekerlek: zaman'
_AMPLITUDE_STEPS_PER_DOUBLING = 16
_SHOT_PLAY_INTERVAL_MS = 2000


def _available_memory():
    """Available physical memory, or None when the host has no usable estimate."""
    if sys.platform == 'win32':
        import ctypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32),
                        ('total', ctypes.c_uint64), ('available', ctypes.c_uint64),
                        ('remaining', ctypes.c_uint64 * 5)]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.available
        except (AttributeError, OSError):
            return None
    elif hasattr(os, 'sysconf'):
        try:
            return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        except (ValueError, OSError):
            pass
    return None


STYLE = '''
QWidget { font-family: "Segoe UI"; font-size: 10pt; color: #253649; }
QMainWindow, QWidget#root { background: #f4f6f9; }
QLabel#title { font-size: 17pt; font-weight: 650; color: #18364a; }
QLabel#subtitle, QLabel#hint { color: #6d7c8a; }
QLabel#section { font-size: 12pt; font-weight: 600; }
QPushButton { background: white; border: 1px solid #d8e0e8; padding: 7px 14px; border-radius: 5px; }
QPushButton:hover { background: #edf4fa; border-color: #98b8ce; }
QPushButton:checked { background: #e1eef8; border-color: #98b8ce; }
QPushButton:disabled { color: #9aa5af; background: #f3f5f7; }
QPushButton#primary { color: white; background: #22628c; border-color: #22628c; }
QLineEdit, QDoubleSpinBox, QSpinBox { background: white; border: 1px solid #d8e0e8; border-radius: 4px; padding: 4px; }
QTableWidget { background: white; border: 1px solid #dce3ea; gridline-color: #eef1f5; selection-background-color: #e1eef8; selection-color: #18364a; }
QTableWidget::item { padding: 5px; }
QHeaderView::section { background: #f6f8fa; border: 0; border-bottom: 1px solid #dce3ea; padding: 7px; color: #637587; }
QTabWidget::pane { border: 1px solid #dce3ea; background: white; }
QTabBar::tab { padding: 7px 16px; background: #eef2f6; border: 0; }
QTabBar::tab:selected { background: white; color: #22628c; }
QPlainTextEdit { background: white; border: 0; padding: 8px; font-family: Consolas; font-size: 9pt; }
QSplitter::handle { background: #f4f6f9; }
QStatusBar { background: #eaf0f5; color: #637587; }
QProgressBar { border: 0; background: #e3ebf2; height: 4px; }
QProgressBar::chunk { background: #397ca6; }
QToolBar { background: #ffffff; border: 0; border-bottom: 1px solid #dce3ea; spacing: 4px; padding: 3px; }
QToolBar QPushButton, QToolBar QToolButton { padding: 4px 7px; border-radius: 3px; }
QToolBar QDoubleSpinBox, QToolBar QSpinBox { padding: 2px; }
QToolBar QLabel#section { font-size: 10pt; }
QFrame#shotAmplitudeControl { background: #fbfdff; border: 1px solid #bdcedd; border-radius: 5px; }
QLabel#shotAmplitudeLabel { color: #34546b; }
QSlider#shotAmplitudeSlider::groove:horizontal { height: 4px; background: #d9e4ef; border-radius: 2px; }
QSlider#shotAmplitudeSlider::handle:horizontal { width: 12px; margin: -4px 0; background: #28668e; border-radius: 6px; }
QSlider#shotAmplitudeSlider::handle:disabled { background: #a1adba; }
QToolButton#shotAmplitudeReset, QToolButton#shotPlayButton { padding: 2px 4px; }
QToolButton#shotPlayButton:checked { background: #e1eef8; border: 1px solid #b7ccde; }
QMenuBar#shotMenuBar { background: #226bb7; color: #f0f5fa; border-bottom: 1px solid #1c5998; padding: 1px 4px; }
QMenuBar#shotMenuBar::item { padding: 5px 10px; color: #f0f5fa; background: transparent; border-radius: 3px; }
QMenuBar#shotMenuBar::item:selected { background: #1b578f; color: white; }
QMenuBar#shotMenuBar::item:pressed { background: #154976; color: white; }
QMenuBar#shotMenuBar::item:disabled { color: #cbdff2; }
QMenu { background: white; border: 1px solid #cfd9e3; padding: 4px; }
QMenu::item { padding: 6px 24px 6px 16px; }
QMenu::item:selected { background: #e3edf6; color: #185c87; }
QMenu::item:disabled { color: #8795a4; }
QMenu::separator { height: 1px; background: #e3e9ef; margin: 3px 8px; }
QTabBar::tab { padding: 9px 15px; background: #f1f5f9; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #185c87; background: white; border-bottom-color: #267fb4; }
QTabBar::tab:hover { background: #e9f2fa; }
QDialog#contextSidebar { background: white; }
QWidget#contextHeader { background: #edf4fa; border-bottom: 1px solid #dce5ee; }
QLabel#contextTitle { color: #204761; font-size: 11pt; font-weight: 600; }
QWidget#shotTraceNavigator { background: #f4f6f9; border-top: 1px solid #d8e0e8; }
QScrollBar#shotTraceScroll::handle:horizontal {
    background: #8aa6be; border: 1px solid #7896ae; border-radius: 3px; min-width: 22px;
}
QScrollBar#shotTraceScroll::handle:horizontal:hover { background: #6b92b1; }
QScrollBar#shotTraceScroll::handle:horizontal:disabled { background: #dce5ec; border-color: #d1dce5; }
QScrollArea { background: white; }
QScrollArea > QWidget > QWidget { background: white; }
QPushButton:focus, QToolButton:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus { border: 1px solid #267fb4; }
'''


def configure_app(app):
    app.setOrganizationName('SEG-D Imager')
    app.setApplicationName('SEG-D Imager')
    app.setApplicationVersion(__version__)
    app.setStyle('Fusion')
    # The offscreen Qt platform has no system font discovery on Windows.
    if sys.platform == 'win32':
        folder = Path(os.environ.get('WINDIR', 'C:/Windows'))/'Fonts'
        for name in ('segoeui.ttf', 'segoeuib.ttf', 'consola.ttf'):
            QFontDatabase.addApplicationFont(str(folder/name))
    app.setFont(QFont('Segoe UI', 10))
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor('#f4f6f9'))
    palette.setColor(QPalette.ColorRole.WindowText, QColor('#253649'))
    palette.setColor(QPalette.ColorRole.Base, QColor('white'))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor('#f9fbfd'))
    palette.setColor(QPalette.ColorRole.Text, QColor('#253649'))
    palette.setColor(QPalette.ColorRole.Button, QColor('white'))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor('#253649'))
    palette.setColor(QPalette.ColorRole.Highlight, QColor('#e1eef8'))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor('#18364a'))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)


def file_order(path):
    path = Path(path)
    return natural_key(path.name), natural_key(str(path.parent))


class WorkerSignals(QObject):
    result = Signal(object)
    finished = Signal(int)


class Worker(QRunnable):
    def __init__(self, token, function):
        super().__init__()
        self.token, self.function = token, function
        self.signals = WorkerSignals()

    def run(self):
        try:
            self.signals.result.emit((self.token, self.function(), None))
        except Exception as error:
            self.signals.result.emit((self.token, None, f'{getattr(error, "code", type(error).__name__)}: {error}'))
        finally:
            self.signals.finished.emit(self.token)


class MainWindow(QMainWindow):
    def __init__(self, *, fullscreen_on_load=True, all_traces_on_load=True):
        super().__init__()
        self._window_caption = None
        self._application_menu_bar = None
        if sys.platform == 'win32' and not WINDOWS_CAPTION_COLOR:
            # Keep the native resize frame while drawing our own title row.
            self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.CustomizeWindowHint |
                                Qt.WindowType.WindowSystemMenuHint)
        self.setWindowTitle(f'SEG-D Imager v{__version__} · QC Viewer')
        self.resize(1400, 900)
        self.inspections: dict[str, Inspection] = {}
        self.entries: list[Record | dict] = []
        self.selected: Record | None = None
        self._token = 0
        self._preview_token = -1
        self._preview_key = None
        self._preview_cache = OrderedDict()
        self._preview_cache_bytes = 0
        self._prefetch = None
        self._prefetch_settings = None
        self._prefetch_attempted = set()
        self._prefetch_cycle_signature = None
        self._navigation_direction = 1
        self._prefetch_timer = QTimer(self)
        self._prefetch_timer.setSingleShot(True)
        self._prefetch_timer.setInterval(120)
        self._prefetch_timer.timeout.connect(self.prefetch_neighbor)
        self._record_traces = []
        self._scope_traces = []
        self._scope_intervals = ()
        self._scope_line_starts = ()
        self._filter_scope_error = None
        self._record_lines = ()
        self._line_page_starts = ()
        self._receiver_lines = None
        self._selected_line_ids = None
        self.raw_reference = RawReferenceController(self)
        self._line_time_window = None
        self._workers = {}
        self._cancels = {}
        self._scan_tokens: dict[int, str] = {}
        self._background_tokens = set()
        self._pending_paths = []
        self._known_paths = set()
        self._removed_shots: dict[str, set[str]] = {}
        self._synthetic_paths = set()
        self._closing = False
        self._fullscreen_on_load = fullscreen_on_load
        self._all_traces_on_load = all_traces_on_load
        self._all_traces_available = False
        self._all_traces_wide = False
        self._detail_display_mode = 'wtva'
        self._display_mode_manual = False
        self._page_start = 0
        self._page_history = []
        self._qc_initial_view = False
        self._reset_page_horizontal = False
        self._trace_pan_window = None
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(150)
        self._refresh_timer.timeout.connect(self.refresh_table)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self._viewport_jobs = {}
        self._viewport_requests = set()
        self._viewport_timer = QTimer(self)
        self._viewport_timer.setSingleShot(True)
        self._viewport_timer.setInterval(16)
        self._viewport_timer.timeout.connect(self._start_viewport_frames)
        self.setAcceptDrops(True)
        root = QWidget(objectName='root')
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(3)
        self.navigation_toolbar = QToolBar('Atış gezinme', self)
        self.navigation_toolbar.setObjectName('shotNavigationToolbar')
        self.navigation_toolbar.setMovable(False)
        self.navigation_toolbar.setFloatable(False)
        self.addToolBar(self.navigation_toolbar)
        self.command_actions = CommandActions(self)
        self.list_button = QPushButton('Atış listesi')
        self.list_button.setCheckable(True)
        self.list_button.setChecked(False)
        self.list_button.setToolTip('Atış listesini aç/kapat · F6. Görünümden gizlemek işlemden dışlamak değildir.')
        self.navigation_toolbar.addWidget(self.list_button)
        self.shot_previous = QPushButton('←')
        self.shot_next = QPushButton('→')
        for button,text,step in ((self.shot_previous, 'Önceki atış · Alt+P / Alt+Sol', -1),
                                   (self.shot_next, 'Sonraki atış · Alt+N / Alt+Sağ', 1)):
            button.setFixedWidth(30)
            button.setToolTip(text)
            button.setAccessibleName(text)
            button.clicked.connect(lambda checked=False,d=step:self.move_record(d))
            self.navigation_toolbar.addWidget(button)
        self.data_toolbar=ToolPage('Veri Yükleme')
        self.display_toolbar=ToolPage('Görünüm')
        self.filter_toolbar = QWidget()
        self.filter_toolbar.title = 'Filter'
        self.gain_toolbar=ToolPage('Gain')
        self.linear_noise_toolbar=ToolPage('Çizgisel Gürültü Kontrol')
        self.comparison_toolbar=ToolPage('İnceleme')
        self.context_pages = {
            'veri': self.data_toolbar, 'gorunum': self.display_toolbar,
            'filtre': self.filter_toolbar, 'kazanc': self.gain_toolbar,
            'inceleme': self.comparison_toolbar, 'cizgisel': self.linear_noise_toolbar,
        }
        for key, page in self.context_pages.items():
            page.setObjectName('shot'+key.title()+'Parameters')
        self.context_sidebar = ToolWindow(self, 'SEG-D · Araçlar', align_right=True)
        self.context_sidebar.setObjectName('contextSidebar')
        self.context_sidebar.setMinimumSize(280, 330)
        self.context_sidebar.resize(350, 570)
        context_layout=QVBoxLayout(self.context_sidebar)
        context_layout.setContentsMargins(0,0,0,0)
        context_layout.setSpacing(0)
        context_header=QWidget(objectName='contextHeader')
        context_header_row=QHBoxLayout(context_header)
        context_header_row.setContentsMargins(12,5,6,5)
        self.context_title=QLabel('Görünüm',objectName='contextTitle')
        context_header_row.addWidget(self.context_title,1)
        self.gain_info_button=QToolButton()
        self.gain_info_button.setText('i Bilgi')
        self.gain_info_button.setAccessibleName('Gain ve AGC yöntemleri hakkında bilgi')
        self.gain_info_button.setToolTip('Gain / AGC yöntemlerini ve parametrelerini açıkla; ayarlar değişmez.')
        self.gain_info_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.gain_info_button.setFixedSize(65,26)
        self.gain_info_button.setStyleSheet('QToolButton { color: #20658f; border: 1px solid #dbe6ef; border-radius: 4px; background: #f6faff; } QToolButton:hover, QToolButton:focus { border-color: #267fb4; background: #e8f3fc; }')
        self.gain_info_button.hide()
        context_header_row.addWidget(self.gain_info_button)
        self.context_close=QPushButton('×')
        self.context_close.setFixedSize(28,28)
        self.context_close.setStyleSheet('padding: 0; border: 0; font-size: 16pt; color: #52718a;')
        self.context_close.setAccessibleName('Araç penceresini kapat')
        self.context_close.setToolTip('Araç penceresini kapat · Esc')
        context_header_row.addWidget(self.context_close)
        context_layout.addWidget(context_header)
        self.context_stack=QStackedWidget()
        context_layout.addWidget(self.context_stack,1)
        for page in self.context_pages.values():self.context_stack.addWidget(page)
        self._context_key='gorunum'
        self._context_open=False
        left = self.navigator = QWidget()
        self.context_pages['liste']=left
        self.context_stack.addWidget(left)
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 4, 0)
        list_actions = QHBoxLayout()
        self.list_add_button = self.command_actions.button(self.command_actions.open_files, text='Atış ekle…')
        self.list_remove_button = QPushButton('Listeden çıkar')
        self.list_remove_button.setEnabled(False)
        self.list_remove_button.setToolTip('Seçili atışları oturum listesinden çıkar. Kaynak dosyalar diskte kalır.')
        self.list_remove_button.clicked.connect(self.remove_selected_shots)
        list_actions.addWidget(self.list_add_button)
        list_actions.addWidget(self.list_remove_button)
        list_actions.addStretch()
        ll.addLayout(list_actions)
        ll.addWidget(QLabel('SEG-D dosyalarını listeye sürükleyip bırakın.', objectName='hint'))
        self.data_toolbar.addWidget(QLabel('İÇE AKTAR'))
        self.data_toolbar.addWidget(QLabel('Dosya ve klasör ekleme: üstteki Dosya menüsü veya Atış listesi.\n'
                                          'PNG ve teknik JSON çıktıları: Raporlar menüsü.'))
        self.data_toolbar.addSeparator()
        self.data_toolbar.addWidget(QLabel('Okuyucu profili'))
        self.reader_profile = QComboBox()
        for label, identifier in profile_selections()[:2]:
            self.reader_profile.addItem('Otomatik + Rev 1.0 süre profili' if identifier == 'rev1-duration-8058' else label, identifier)
        self.reader_profile.setToolTip('Otomatik: Rev 2.0/2.1/3.0/3.1 ve örnek kodu dosya başlığından belirlenir.\n'
                                      'Rev 1.0: extension içermeyen Rev 1.0 kayıtları için açık süre/örnek ve skew kuralı.\n'
                                      'Revizyona sabit profil, başka revizyonu kabul etmez. Üretici/saha doğrulaması ve kalibrasyon yok.\n'
                                      'Profil değişikliği listeyi yeniden tarar.')
        self.reader_profile.currentIndexChanged.connect(self.reload_sources)
        self.data_toolbar.addWidget(self.reader_profile)
        self.search = QLineEdit()
        self.search.setPlaceholderText('Dosya veya FFID ara…')
        self.search.textChanged.connect(self.filter_rows)
        ll.addWidget(self.search)
        self.table = ShotListTable()
        self.table.setAccessibleName('Atış listesi')
        self.table.files_dropped.connect(self.add_dropped_paths)
        self.table.setHorizontalHeaderLabels(['Dosya / kayıt', 'FFID', 'İz', 'Durum'])
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 53), (2, 52), (3, 78)):
            self.table.setColumnWidth(column, width)
        self.table.currentCellChanged.connect(self.select_row)
        self.table.itemSelectionChanged.connect(self.update_remove_button)
        self.table.setAlternatingRowColors(True)
        ll.addWidget(self.table)
        nav = QHBoxLayout()
        previous = QPushButton('← Önceki')
        previous.clicked.connect(lambda: self.move_record(-1))
        following = QPushButton('Sonraki →')
        following.clicked.connect(lambda: self.move_record(1))
        nav.addWidget(previous)
        nav.addWidget(following)
        refresh = QPushButton('Yenile')
        refresh.clicked.connect(self.reload_sources)
        nav.addWidget(refresh)
        ll.addLayout(nav)
        self.summary = QLabel('0 kayıt · 0 tanı')
        self.summary.setObjectName('hint')
        self.summary.setWordWrap(True)
        ll.addWidget(self.summary)
        self.heading = QLabel('Atış kaydını seçin', objectName='section')
        self.heading.setMinimumWidth(130)
        self.navigation_toolbar.addWidget(self.heading)
        self._add_display_amplitude_controls()
        self.settings_button = QPushButton('Parametreler')
        self.details_button = QPushButton('Ayrıntılar')
        self.focus_button = QPushButton('Tam ekran · F11')
        for button in (self.settings_button,self.details_button,self.focus_button):
            button.setCheckable(True)
            self.navigation_toolbar.addWidget(button)
        self.settings_button.setChecked(False)
        self.settings_button.setToolTip('Seçili bölümün araç penceresini aç/kapat.')
        self.details_button.setToolTip('Kayıt ayrıntıları ve spektrum penceresini aç/kapat.')
        self.notice = QLabel('Deneysel SEG-D okuyucu · Sınırlı ham örnek profilleri · Kalibrasyon ve saha doğrulaması yok',
                             objectName='hint', wordWrap=True)
        self.data_toolbar.addWidget(self.notice)
        self.sample_info = QLabel('Dosya ve klasörleri pencereye sürükleyebilirsiniz.')
        self.sample_info.setObjectName('hint')
        self.sample_info.setWordWrap(True)
        self.data_toolbar.addWidget(self.sample_info)
        viewport_controls = self.display_toolbar
        self.trace_page_info = QLabel('İz sayfası —', objectName='hint', wordWrap=True)
        viewport_controls.addWidget(self.trace_page_info)
        page_row = QWidget()
        page_layout = QHBoxLayout(page_row)
        page_layout.setContentsMargins(0, 0, 0, 0)
        self.page_previous = QPushButton('«')
        self.page_previous.setToolTip('Önceki ardışık kanal sayfası')
        self.page_previous.setAccessibleName('Önceki iz sayfası')
        self.page_previous.clicked.connect(lambda: self.change_trace_page(-1))
        self.page_start = QSpinBox()
        self.page_start.setPrefix('İz ')
        self.page_start.setRange(1, 1)
        self.page_start.setMaximumWidth(100)
        self.page_start.setToolTip('Başlangıç iz sırasını girin ve Enter’a basın. Sıra, seçili iz grubundaki konumu gösterir.')
        self.page_start.setAccessibleName('Sayfanın başlangıç iz sırası')
        self.page_start.editingFinished.connect(self.jump_to_trace)
        self.page_next = QPushButton('»')
        self.page_next.setToolTip('Sonraki ardışık kanal sayfası')
        self.page_next.setAccessibleName('Sonraki iz sayfası')
        self.page_next.clicked.connect(lambda: self.change_trace_page(1))
        for widget in (self.page_previous, self.page_start, self.page_next):
            page_layout.addWidget(widget)
        page_layout.addStretch()
        viewport_controls.addWidget(page_row)
        self.all_traces_action = QAction('Tüm izler', self)
        self.all_traces_action.setCheckable(True)
        self.all_traces_action.toggled.connect(self.toggle_all_traces)
        self.sync_trace_page_controls()
        viewport_controls.addSeparator()
        viewport_controls.addWidget(QLabel('SUNUM'))
        fit = QPushButton('Genel bakış')
        fit.setToolTip('Yüklü iz sayfasını ve okunmuş zaman aralığını sığdırır. Çift tıklama da aynı işlevdedir.')
        viewport_controls.addWidget(fit)
        first_second=QPushButton('İlk 1 s')
        first_second.clicked.connect(self.show_first_second)
        qc=QPushButton('QC · WT/VA')
        qc.clicked.connect(lambda:self.set_display_preset('qc'))
        viewport_controls.addWidget(qc)
        raw=self.command_actions.button(self.command_actions.raw_reference)
        self.raw_button=raw
        self.navigation_toolbar.insertWidget(self.navigation_toolbar.actions()[-3],raw)
        viewport_controls.addSeparator()
        viewport_controls.addWidget(QLabel('Baş.'))
        self.time_start = QDoubleSpinBox()
        self.time_start.setDecimals(6)
        self.time_start.setRange(-86400.,86400.)
        self.time_start.setSingleStep(.1)
        self.time_start.setSuffix(' s')
        self.time_start.setMaximumWidth(96)
        self.time_start.setAccessibleName('Görünür başlangıç zamanı, saniye')
        self.time_start.valueChanged.connect(self.change_time_start)
        viewport_controls.addWidget(self.time_start)
        viewport_controls.addWidget(QLabel('Süre'))
        self.time_span = QDoubleSpinBox()
        self.time_span.setDecimals(6)
        self.time_span.setRange(.000001,86400.)
        self.time_span.setSingleStep(.25)
        self.time_span.setSuffix(' s')
        self.time_span.setMaximumWidth(96)
        self.time_span.setAccessibleName('Görünür süre, saniye')
        self.time_span.valueChanged.connect(self.change_time_span)
        viewport_controls.addWidget(self.time_span)
        self.aspect_lock = QCheckBox('Oranı koru')
        self.aspect_lock.setToolTip('Pencere/panel boyutu değişince zaman–iz ekran oranını korur. Veri sınırlarında sınırlanır.\nFiziksel mesafe veya jeolojik eğim ölçeği değildir. Zoom iki eksende bağımsızdır.')
        self.reference_lock=QCheckBox('Lock Reference')
        self.reference_lock.setToolTip('İlk referans atış/sayfa P98 değerini sonraki kayıtlarda sabit tutar. Fiziksel kalibrasyon değildir.\nBand/DC/dt/kanal türü veya kaynak profili değişince referans yenilenir.')
        self.reference_lock.toggled.connect(self.change_reference_lock)
        self.display_mode=QComboBox()
        self.display_mode.addItem('Wiggle dolgu · WT/VA','wtva')
        self.display_mode.addItem('Wiggle','wiggle')
        self.display_mode.addItem('Yoğunluk','density')
        self.display_mode.addItem('Auto Display','auto')
        self.display_mode.setMaximumWidth(178)
        self.display_mode.setAccessibleName('Çizim türü')
        self.display_mode.setToolTip('Auto Display, iz başına 2 fiziksel pikselin altında Yoğunluk, '
                                     '2–5 arasında Wiggle, 5 ve üzerinde Wiggle dolgu gösterir. '
                                     'Diğer seçimler yakınlaştırırken sabit kalır. Tüm izler korunur.')
        self.display_mode.currentIndexChanged.connect(self.choose_display_mode)
        self.display_mode.activated.connect(self.choose_display_mode)
        viewport_controls.addWidget(self.display_mode)
        viewport_controls.addWidget(QLabel('Yoğunluk renk paleti'))
        self.density_colors = QComboBox()
        self.density_colors.setAccessibleName('Yoğunluk renk paleti')
        self.density_colors.setToolTip('İşaretli genliğin renklerini seçer. Sıfır paletin ortasındadır.')
        for key, (label, *_colors) in DENSITY_PALETTES.items():
            self.density_colors.addItem(label, key)
        self.density_colors.currentIndexChanged.connect(self.change_density_colors)
        viewport_controls.addWidget(self.density_colors)
        viewport_controls.addSeparator()
        viewport_controls.addWidget(QLabel('Alıcı hatları'))
        line_row = QWidget()
        line_layout = QHBoxLayout(line_row)
        line_layout.setContentsMargins(0, 0, 0, 0)
        for label, name in (('İlk sıra', 'line_start'), ('Hat sayısı', 'line_count')):
            spin = QSpinBox()
            spin.setRange(1, 1)
            spin.setEnabled(False)
            spin.setAccessibleName(label if name == 'line_count' else 'İlk alıcı hattının sırası')
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self.change_receiver_lines)
            setattr(self, name, spin)
            line_layout.addWidget(QLabel(label))
            line_layout.addWidget(spin)
        viewport_controls.addWidget(line_row)
        self.all_lines_button = QPushButton('Tüm hatlar')
        self.all_lines_button.setEnabled(False)
        self.all_lines_button.setToolTip('Korunan hat seçimini kaldırır; bu ve sonraki atışların tüm hatlarını gösterir.')
        self.all_lines_button.clicked.connect(self.show_all_receiver_lines)
        viewport_controls.addWidget(self.all_lines_button)
        self.line_info = QLabel('Alıcı hattı bilgisi için kayıt seçin.', objectName='hint', wordWrap=True)
        viewport_controls.addWidget(self.line_info)
        self.settings_panel = self.context_sidebar
        self.gain = GainFactorSpinBox()
        self.gain.setRange(.1, 20.)
        self.gain.setSingleStep(.25)
        self.gain.setValue(1.)
        self.gain.setSuffix(' ×')
        self.gain.setMinimumHeight(32)
        self.gain.setAccessibleName('Gain Factor (×)')
        self.clip_spin=QDoubleSpinBox()
        self.clip_spin.setRange(.1,10.)
        self.clip_spin.setDecimals(2)
        self.clip_spin.setSingleStep(.25)
        self.clip_spin.setValue(1.5)
        self.clip_spin.setSuffix(' × P98')
        self.clip_spin.setMinimumHeight(32)
        self.clip_spin.setAccessibleName('Clip (× P98)')
        self.clip_spin.setToolTip('Yalnız çizim: ±clip × P98 sonrası salınım sınırlanır. ADC doygunluğu veya veri düzeltmesi değildir; ham imleç değeri değişmez.')
        inspection=QPushButton('İnceleme görünümü')
        inspection.clicked.connect(lambda:self.set_display_preset('inspection'))
        viewport_controls.addWidget(first_second)
        self.normalization=QComboBox()
        self.normalization.addItem('Record / Page P98','global')
        self.normalization.addItem('Per-Trace P98 (Legacy)','trace')
        self.normalization.setAccessibleName('Amplitude Reference')
        self.normalization.setToolTip('İz başına ölçek zayıf izleri büyütür; izler arası genlik karşılaştırması için ortak ölçeğe dönün. AGC değildir.')
        self.normalization.currentIndexChanged.connect(self.apply_display_controls)
        self.normalization.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.normalization.setMinimumContentsLength(10)
        reference_reset=self.reference_reset=QPushButton('Reset Reference')
        reference_reset.clicked.connect(lambda:self.comparison.reset_reference())
        for control in (self.normalization, self.reference_lock, self.reference_reset, self.clip_spin):
            control.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.view_status = QLabel('Yalnız görünüm · ham örnekler korunur', objectName='hint', wordWrap=True)
        viewport_controls.addWidget(self.view_status)
        # Capacity only, no up-front allocation. Allow up to three processed shots
        # plus working room on hosts with at least 4 GiB currently available.
        cache_mib = 256 if (_available_memory() or 0) >= 4 * 1024**3 else 160
        self.waveform = Waveform(cache_bytes=cache_mib * 1024**2)
        self._applied_gain_method='off'
        self.comparison = ShotComparison(self.waveform)
        self.raw_waveform = self.comparison.raw_waveform
        for wave in (self.waveform, self.raw_waveform):
            wave.async_wiggle_frames = True
            wave.frame_requested.connect(self._request_viewport_frame)
        self.waveform.enable_trace_hover(self.format_trace_hover)
        self.raw_waveform.enable_trace_hover(self.format_trace_hover)
        self.waveform.cursor.connect(self.statusBar().showMessage)
        self.raw_waveform.cursor.connect(self.statusBar().showMessage)
        fit.clicked.connect(self.waveform.reset_view)
        self.waveform.viewport_changed.connect(self.sync_viewport)
        self.aspect_lock.toggled.connect(self.waveform.set_aspect_locked)
        canvas = QWidget()
        grid = QGridLayout(canvas)
        grid.setContentsMargins(0,0,0,0)
        grid.setSpacing(0)
        grid.setRowStretch(0, 1)
        grid.addWidget(self.comparison,0,0)
        self.time_scroll = QScrollBar(Qt.Orientation.Vertical)
        self.time_scroll.valueChanged.connect(self.scroll_time)
        grid.addWidget(self.time_scroll, 0, 1)
        grid.addWidget(self.create_trace_navigator(), 1, 0, 1, 2)
        for widget in (self, self.trace_scroll, self.time_scroll):
            widget.installEventFilter(self.comparison)
        self.raw_waveform.viewport_changed.connect(self._sync_raw_tab_viewport)
        layout.addWidget(canvas, 1)
        self.details_window = ToolWindow(self, 'SEG-D · Ayrıntılar ve Spektrum')
        self.details_window.setMinimumSize(480, 290)
        self.details_window.resize(780, 490)
        details_layout = QVBoxLayout(self.details_window)
        details_layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        details_layout.addWidget(self.tabs)
        self.info = QPlainTextEdit()
        self.hex = QPlainTextEdit()
        self.diagnostics = QPlainTextEdit()
        for editor, title in ((self.info, 'Kayıt bilgisi'), (self.hex, 'Başlık (hex)'), (self.diagnostics, 'Tanılar')):
            editor.setReadOnly(True)
            self.tabs.addTab(editor, title)
        self.spectrum = Spectrum(self.waveform, submit_analysis=self._submit_spectrum_analysis)
        self.tabs.addTab(self.spectrum,'Spektrum')
        self.waveform.display_changed.connect(self.display_changed)
        self.waveform.trace_selected.connect(lambda j:self.spectrum.trace.setValue(j+1))
        self.spectrum.trace.valueChanged.connect(lambda value:self.waveform.set_selected_trace(value-1))
        self.info.setPlainText('Kaynak dosyalar salt okunur açılır.\n\nFFID bir küresel source-event kimliği değildir.\nGeometri, korelasyon ve fiziksel birim henüz doğrulanmaz.\nBu sürümde düzenleme ve stack üretimi yoktur.')
        self.details_button.toggled.connect(self._toggle_details_window)
        self.details_window.finished.connect(lambda _: self.details_button.setChecked(False))
        self.viewport_info = QLabel(_WHEEL_ZOOM_HINT, objectName='hint')
        self.viewport_info.setToolTip(_WHEEL_ZOOM_HINT)
        self.viewport_info.setWordWrap(False)
        self.viewport_info.setMinimumWidth(0)
        self.viewport_info.setFixedHeight(22)
        self.viewport_info.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Fixed)
        self.statusBar().setFixedHeight(26)
        self.statusBar().addPermanentWidget(self.viewport_info,1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setMaximumWidth(120)
        self.progress.hide()
        self.data_toolbar.addWidget(self.progress)
        self.cancel_button = QPushButton('Taramayı iptal et')
        self.cancel_button.clicked.connect(self.cancel_scan)
        self.cancel_button.hide()
        self.data_toolbar.addWidget(self.cancel_button)
        self.compare_button=QPushButton('Ham / işlenmiş karşılaştır')
        self.compare_button.setCheckable(True)
        self.compare_button.setToolTip('Filtreli ve Ham sekmelerini tam ekranda açar. Atış ekranında Tab ile geçiş yapın.')
        self.comparison_toolbar.addWidget(self.compare_button)
        comparison_shortcuts = QWidget()
        shortcut_row = QHBoxLayout(comparison_shortcuts)
        shortcut_row.setContentsMargins(0, 0, 0, 0)
        for text, section in (('Filter ayarları…', 'filtre'), ('Gain ayarları…', 'kazanc')):
            shortcut = QPushButton(text)
            shortcut.clicked.connect(lambda checked=False, target=section: self.open_context(target))
            shortcut_row.addWidget(shortcut)
        self.comparison_toolbar.addWidget(comparison_shortcuts)
        viewport_controls.addSeparator()
        viewport_controls.addWidget(QLabel('İz aralığı'))
        self.single_trace_pitch=QComboBox()
        for text,value in (('Sık · 8 px',8.),('Dengeli · 12 px',12.),('Geniş · 18 px',18.),('Alanı doldur',None)):
            self.single_trace_pitch.addItem(text,value)
        self.single_trace_pitch.setCurrentIndex(self.single_trace_pitch.findData(None))
        self.comparison.set_single_trace_pitch(self.single_trace_pitch.currentData())
        self.single_trace_pitch.setAccessibleName('Tek görünümde başlangıç iz aralığı, mantıksal piksel')
        self.single_trace_pitch.setToolTip('Yüklenen kanal sayfası için başlangıç aralığı; dar ekranda sınırlanır. Zoom sırasında çerçeve sabit kalır ve izler büyür. Fiziksel uzaklık değildir.')
        self.single_trace_pitch.currentIndexChanged.connect(lambda:self.comparison.set_single_trace_pitch(self.single_trace_pitch.currentData()))
        viewport_controls.addWidget(self.single_trace_pitch)
        viewport_controls.addWidget(self.aspect_lock)
        self.amplitude_mode=QComboBox()
        self.amplitude_mode.addItem('Ortak P98 · ham referans','shared')
        self.amplitude_mode.addItem('Ayrı P98 · şekil','independent')
        self.amplitude_mode.setAccessibleName('Karşılaştırma için genlik referansı')
        self.amplitude_mode.setToolTip('Ortak P98 iki görünümde de ham referansı kullanır. '
                                      'Ayrı P98 ile her görünüm kendi ölçeğinde çizilir ve dalga şekli karşılaştırılır.')
        self.comparison_toolbar.addWidget(self.amplitude_mode)
        self.comparison_toolbar.addSeparator()
        detail_shortcut=QPushButton('Başlık / Spektrum')
        detail_shortcut.clicked.connect(self.details_button.toggle)
        self.comparison_toolbar.addWidget(detail_shortcut)
        self._build_region_controls()
        self.comparison_toolbar.addSeparator()
        self.comparison_toolbar.addWidget(inspection)
        self.compare_button.toggled.connect(self.change_comparison_mode)
        self.amplitude_mode.currentIndexChanged.connect(self.change_amplitude_mode)
        self.clip_spin.valueChanged.connect(self.waveform.set_clip)
        self._comparison_fullscreen = False
        self._last_comparison_enabled=False
        self.change_comparison_mode()
        self.gain_controls=GainControls(self,self.gain_toolbar)
        self.gain_help=GainHelpControls(self)
        self.gain_info_button.clicked.connect(self.gain_help.show_selected)
        self.fk_window = None
        self.filter_controls = FilterControls(self, self.filter_toolbar)
        self.linear_noise_controls = LinearNoiseControls(self, self.linear_noise_toolbar)
        self.image_export = ImageExportController(self)
        self.context_stack.setCurrentWidget(self.display_toolbar)
        self.context_sidebar.hide()
        self.context_close.clicked.connect(self.close_context)
        self.context_sidebar.finished.connect(lambda _: self.close_context())
        self._build_application_menu()
        self.context_sidebar.escape_handler=lambda: self._context_key in ('inceleme','cizgisel') and self.area_selection.escape()
        self.details_window.escape_handler=lambda: self.tabs.currentWidget() is self.spectrum and self.area_selection.escape()
        self.settings_button.toggled.connect(lambda enabled:self.open_context(self._context_key) if enabled else self.close_context())
        self.list_button.toggled.connect(lambda enabled:self.open_context('liste') if enabled else self.close_context() if self._context_key=='liste' else None)
        self.statusBar().showMessage('Hazır · Ham veriye yazılmaz · Geometri bağımlı işlemler henüz kapalı')
        for key, delta in (('Alt+P', -1), ('Alt+N', 1), ('Alt+Left', -1), ('Alt+Right', 1)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(lambda d=delta: self.move_record(d))
        self.focus_button.toggled.connect(self.set_focus_view)
        focus_action = QShortcut(QKeySequence('F11'), self)
        focus_action.activated.connect(self.focus_button.toggle)
        escape_action=QShortcut(QKeySequence('Escape'),self)
        escape_action.activated.connect(self.escape_view)
        list_action=QShortcut(QKeySequence('F6'),self)
        list_action.activated.connect(self.list_button.toggle)
        for key, delta in (('PgUp', -1), ('PgDown', 1)):
            for wave in (self.waveform, self.raw_waveform):
                shortcut = QShortcut(QKeySequence(key), wave)
                shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
                shortcut.activated.connect(lambda d=delta: self.pan_trace_page(d))
            time_shortcut = QShortcut(QKeySequence('Shift+' + key), self)
            time_shortcut.activated.connect(lambda d=delta: self.pan_time(d))

    def _add_display_amplitude_controls(self):
        group = QWidget()
        row = QHBoxLayout(group)
        row.setContentsMargins(6, 0, 2, 0)
        row.setSpacing(4)
        frame = QFrame(objectName='shotAmplitudeControl')
        frame.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        frame.setMinimumHeight(26)
        slider_row = QHBoxLayout(frame)
        slider_row.setContentsMargins(7, 2, 7, 2)
        slider_row.setSpacing(2)
        label = QLabel('Genlik', objectName='shotAmplitudeLabel')
        label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        slider = self.amplitude_slider = QSlider(Qt.Orientation.Horizontal, objectName='shotAmplitudeSlider')
        slider.setRange(floor(log2(DISPLAY_AMPLITUDE_MIN) * _AMPLITUDE_STEPS_PER_DOUBLING),
                        ceil(log2(DISPLAY_AMPLITUDE_MAX) * _AMPLITUDE_STEPS_PER_DOUBLING))
        slider.setValue(0)
        slider.setFixedWidth(106)
        slider.setAccessibleName('Ekran genliği sürgüsü')
        slider.setToolTip('Ekran genliği 0,01×–100×. Sola azaltır, sağa artırır. Ortada 1×.')
        slider.setEnabled(False)
        label.setBuddy(slider)
        slider_row.addWidget(label)
        slider_row.addWidget(slider)
        row.addWidget(frame)

        numeric = self.amplitude_factor = GainFactorSpinBox()
        numeric.setDecimals(DISPLAY_AMPLITUDE_DECIMALS)
        numeric.setRange(DISPLAY_AMPLITUDE_MIN, DISPLAY_AMPLITUDE_MAX)
        numeric.setValue(1.)
        numeric.setSingleStep(.01)
        numeric.setSuffix('×')
        numeric.setAlignment(Qt.AlignmentFlag.AlignRight)
        numeric.setKeyboardTracking(False)
        numeric.setFixedWidth(82)
        numeric.setAccessibleName('Ekran genliği çarpanı')
        numeric.setToolTip('0,01×–100× arasında bir değer girin ve Enter’a basın.')
        numeric.setEnabled(False)
        row.addWidget(numeric)

        reset = self.amplitude_reset = QToolButton(objectName='shotAmplitudeReset')
        reset.setText('1×')
        reset.setFixedWidth(30)
        reset.setAccessibleName('Ekran genliğini 1× yap')
        reset.setToolTip('Ekran genliğini 1× yap')
        reset.setEnabled(False)
        row.addWidget(reset)
        reset.clicked.connect(lambda: self._set_display_amplitude(1.))
        slider.valueChanged.connect(self._change_display_amplitude)
        numeric.valueChanged.connect(self._set_display_amplitude)

        play = self.shot_play_button = QToolButton(objectName='shotPlayButton')
        play.setCheckable(True)
        play.setFixedWidth(30)
        play.setEnabled(False)
        play.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
        play.setAccessibleName('Atışları oynat')
        play.setToolTip('Atışları sırayla oynat · Esc durdurur')
        play.toggled.connect(self._toggle_shot_playback)
        row.addWidget(play)
        self._shot_play_timer = QTimer(self, singleShot=True, interval=_SHOT_PLAY_INTERVAL_MS)
        self._shot_play_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._shot_play_timer.timeout.connect(self._play_next_shot)

        self.navigation_toolbar.addWidget(group)
        space = QWidget()
        space.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.navigation_toolbar.addWidget(space)

    def _change_display_amplitude(self, step):
        factor = 2. ** (step / _AMPLITUDE_STEPS_PER_DOUBLING)
        factor = min(DISPLAY_AMPLITUDE_MAX, max(DISPLAY_AMPLITUDE_MIN, factor))
        self._set_display_amplitude(round(factor, DISPLAY_AMPLITUDE_DECIMALS))

    def _set_display_amplitude(self, factor):
        changed = self.waveform.display_amplitude_factor != factor
        self.waveform.set_display_amplitude(factor)
        self.raw_waveform.set_display_amplitude(factor)
        slider = self.amplitude_slider
        if factor == DISPLAY_AMPLITUDE_MIN:
            step = slider.minimum()
        elif factor == DISPLAY_AMPLITUDE_MAX:
            step = slider.maximum()
        else:
            step = round(log2(factor) * _AMPLITUDE_STEPS_PER_DOUBLING)
        with QSignalBlocker(slider), QSignalBlocker(self.amplitude_factor):
            slider.setValue(step)
            self.amplitude_factor.setValue(factor)
        self.amplitude_reset.setEnabled(self.waveform.has_timed_samples and factor != 1.)
        if changed and not self._closing and self.waveform.has_timed_samples:
            self._prefetch_timer.start()

    def _sync_shot_play_button(self):
        button = self.shot_play_button
        playing = button.isChecked()
        icon = QStyle.StandardPixmap.SP_MediaStop if playing else QStyle.StandardPixmap.SP_MediaPlay
        button.setIcon(self.style().standardIcon(icon))
        label = 'Atış oynatmayı durdur' if playing else 'Atışları oynat'
        button.setAccessibleName(label)
        button.setToolTip('Oynatmayı durdur · Esc' if playing else 'Atışları sırayla oynat · Esc durdurur')
        button.setEnabled(playing or self._visible_record_row(1, shots_only=True) is not None)

    def _toggle_shot_playback(self, playing):
        app = QApplication.instance()
        self._sync_shot_play_button()
        if playing:
            app.installEventFilter(self)
            self._navigation_direction = 1
            if self.waveform.preview is not None:
                self._prefetch_timer.start()
            self.statusBar().showMessage('Otomatik atış ilerleme açık · Esc durdurur.', 3000)
            if self.waveform.preview is not None or self._preview_token not in self._workers:
                self._schedule_shot_advance()
        else:
            self._shot_play_timer.stop()
            app.removeEventFilter(self)
            if not self._closing:
                self.statusBar().showMessage('Otomatik atış ilerleme durdu.', 3000)

    def _stop_shot_playback(self, message=None):
        if not self.shot_play_button.isChecked():
            return False
        self.shot_play_button.setChecked(False)
        if message:
            self.statusBar().showMessage(message, 4000)
        return True

    def _schedule_shot_advance(self):
        if self.shot_play_button.isChecked():
            if self._visible_record_row(1, shots_only=True) is not None:
                self._shot_play_timer.start()
            else:
                self._stop_shot_playback('Atış listesinin sonuna ulaşıldı.')

    def _play_next_shot(self):
        if self.shot_play_button.isChecked() and not self.move_record(1, shots_only=True):
            self._stop_shot_playback('Atış listesinin sonuna ulaşıldı.')

    def eventFilter(self, watched, event):
        # Keep Escape available inside floating tools as well as the shot view.
        kind = event.type()
        if kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) and event.key() == Qt.Key.Key_Escape:
            widget = watched if isinstance(watched, QWidget) else None
            while widget is not None and widget is not self:
                widget = widget.parentWidget()
            if widget is self and self.shot_play_button.isChecked():
                event.accept()
                if kind == QEvent.Type.KeyPress:
                    self._stop_shot_playback()
                return True
        return super().eventFilter(watched, event)

    def menuBar(self):
        if self._application_menu_bar is not None:
            return self._application_menu_bar
        return super().menuBar()

    def showEvent(self, event):
        super().showEvent(event)
        if WINDOWS_CAPTION_COLOR and QApplication.platformName() == 'windows':
            color_native_caption(self.winId())

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and self._window_caption is not None:
            self._window_caption.sync_window_state()

    def _build_application_menu(self):
        bar = QMenuBar(self)
        self._application_menu_bar = bar
        if sys.platform == 'win32' and not WINDOWS_CAPTION_COLOR:
            header = QWidget(self)
            rows = QVBoxLayout(header)
            rows.setContentsMargins(0, 0, 0, 0)
            rows.setSpacing(0)
            self._window_caption = WindowCaption(self, header)
            rows.addWidget(self._window_caption)
            rows.addWidget(bar)
            self.setMenuWidget(header)
        else:
            self.setMenuBar(bar)
        bar.setObjectName('shotMenuBar')
        bar.setNativeMenuBar(False)
        bar.setAccessibleName('Uygulama menüsü')
        self.application_menus = {}
        for key, title in (('dosya','&Dosya'), ('gorunum','&Görünüm'), ('filtre','&Filter'),
                           ('kazanc','G&ain'), ('inceleme','İn&celeme'), ('sensorqc','&Sensör QC'),
                           ('raporlar','&Raporlar'), ('yardim','&Yardım')):
            self.application_menus[key] = bar.addMenu(title)

        menus = self.application_menus
        commands = self.command_actions
        menus['dosya'].addActions((commands.open_files, commands.open_folder, commands.reload))
        menus['dosya'].addSeparator()
        menus['raporlar'].addAction(commands.save_image)
        menus['raporlar'].addSeparator()
        menus['raporlar'].addAction(commands.save_report)
        menus['yardim'].addAction(commands.about)

        self.context_menu_actions = {}
        for menu, key, title in (('dosya','veri','Veri yükleme ayarları…'),
                                 ('gorunum','gorunum','Görünüm ayarları…'),
                                 ('filtre','filtre','Filtre ayarları…'),
                                 ('kazanc','kazanc','Gain / AGC ayarları…'),
                                 ('inceleme','inceleme','Spektrum ve alan ayarları…'),
                                 ('sensorqc','sensorqc','Sensör QC paneli…')):
            action = menus[menu].addAction(title)
            action.triggered.connect(lambda checked=False, section=key: self.open_context(section))
            self.context_menu_actions[key] = action

        menus['sensorqc'].addAction('Günlük QC…', lambda: self.open_context('dailyqc'))
        menus['dosya'].addAction(commands.demo)
        menus['gorunum'].addAction(self.all_traces_action)
        menus['gorunum'].addAction('Alanı doldur', self.waveform.reset_view)
        menus['gorunum'].addAction('İlk 1 s', self.show_first_second)
        menus['filtre'].addSeparator()
        menus['filtre'].addAction(commands.band_off_dc_on)
        menus['kazanc'].addAction('Yöntem bilgisi…', self.gain_help.show_selected)
        self.processed_comparison_action = QAction('Ham / işlenmiş karşılaştır', self)
        self.processed_comparison_action.setToolTip(self.compare_button.toolTip())
        self.processed_comparison_action.setCheckable(True)
        self.processed_comparison_action.triggered.connect(self.open_processed_comparison)
        menus['inceleme'].insertAction(self.context_menu_actions['inceleme'], self.processed_comparison_action)
        menus['inceleme'].addAction('Başlık ve spektrum…', lambda: self.details_button.setChecked(True))

    def escape_view(self):
        if self._stop_shot_playback() or self.area_selection.escape():
            return
        self.focus_button.setChecked(False)

    def _build_region_controls(self):
        page=self.comparison_toolbar
        self.sensor_qc = None
        page.addWidget(QLabel('ORTAK ANALİZ ALANI'))
        self.region_mode_button=QPushButton('Alan seç')
        self.region_mode_button.setCheckable(True)
        self.region_mode_button.setAccessibleName('Spektrum için analiz alanı seç')
        area_help = ('Atışta sol tuşla çizin, kutunun içinden taşıyın, kenarından boyutlandırın.\n'
                     'Shift + sürükle: yeni kutu. Ctrl + sürükle: kutuyu taşı. Esc: alanı temizle.')
        self.region_mode_button.setToolTip(area_help)
        self.navigation_toolbar.addWidget(self.region_mode_button)
        self.area_selection = AreaSelectionController(self, self.region_mode_button)
        self.region_manual = QPushButton('Manuel alan seç')
        self.region_manual.setToolTip(area_help)
        page.addWidget(self.region_manual)
        self.region_manual.clicked.connect(self.begin_spectrum_area_selection)
        self.spectrum.manual_area_requested.connect(self.begin_spectrum_area_selection)
        self.spectrum.tilt_area_requested.connect(lambda: self.area_selection.begin('spectrum', tilt=True))
        self.spectrum.manual_area_button.setToolTip(area_help)
        self.region_visible=QPushButton('Görünür alanı seç')
        self.region_visible.clicked.connect(self.select_visible_region)
        page.addWidget(self.region_visible)
        for name,label in (('region_start','Başlangıç (ms)'),('region_end','Bitiş (ms, hariç)')):
            page.addWidget(QLabel(label))
            spin=QDoubleSpinBox()
            spin.setDecimals(6)
            spin.setRange(-86400000.,86400000.)
            spin.setSingleStep(10.)
            spin.setAccessibleName('Spektrum bölgesi '+label)
            spin.setToolTip('Eğimli alanda bu değer sol kenarın zamanıdır.')
            spin.editingFinished.connect(self.apply_edited_region_controls)
            setattr(self,name,spin)
            page.addWidget(spin)
        for name,label in (('region_first','İlk iz sırası (sayfada)'),('region_last','Son iz sırası (dahil)')):
            page.addWidget(QLabel(label))
            spin=QSpinBox()
            spin.setRange(1,1)
            spin.setAccessibleName('Spektrum bölgesi '+label)
            spin.setToolTip('Yüklenen sayfada 1 tabanlı iz sırası; başlık kanal numarası veya mesafe değildir.')
            spin.editingFinished.connect(self.apply_edited_region_controls)
            setattr(self,name,spin)
            page.addWidget(spin)
        self.region_apply=QPushButton('Sınırları uygula')
        self.region_apply.clicked.connect(self.apply_region_controls)
        page.addWidget(self.region_apply)
        self.region_show=QPushButton('Spektrumu göster')
        self.region_show.clicked.connect(self.show_region_spectrum)
        page.addWidget(self.region_show)
        self.region_close=QPushButton('Spektrumu kapat')
        self.region_close.setToolTip('Spektrum ve açıksa İnceleme araç penceresini kapatır. Bölge seçimini saklayıp kaydırma moduna döner.')
        self.region_close.clicked.connect(self.close_region_spectrum)
        page.addWidget(self.region_close)
        self.region_clear=QPushButton('Seçimi temizle')
        self.region_clear.clicked.connect(self.area_selection.escape)
        page.addWidget(self.region_clear)
        self.region_status=QLabel('Yalnız yüklenmiş örnekler · seçim, dışlama veya mute değildir.')
        page.addWidget(self.region_status)
        self.waveform.region_changed.connect(self.on_region_changed)
        self.spectrum.close_requested.connect(self.close_region_spectrum)
        self.spectrum.analysis_changed.connect(self._update_region_analysis_status)
        self._sync_region_controls()

    def show_sensor_qc(self, *, daily=False):
        if self.sensor_qc is None:
            self.sensor_qc = SensorQCWindow(self)
            self.sensor_qc.measurements_changed.connect(self.waveform.clear_trace_hover)
            self.sensor_qc.measurements_changed.connect(self.raw_waveform.clear_trace_hover)
        self.sensor_qc.set_record(self.selected)
        if daily:
            self.sensor_qc.show_daily()
            return
        self.sensor_qc.show_tool()
        self.sensor_qc.verify_trace_samples()

    def format_trace_hover(self, preview, trace):
        record = self.selected
        if record is None or record.uid != preview.record_uid:
            return ''
        source = self.sensor_qc.measurements if self.sensor_qc and self.sensor_qc.record is record else None
        return trace_hover_text(record, trace, source, wired=bool(source and self.sensor_qc.wired))

    def _sync_region_controls(self):
        preview=self.waveform.preview
        available=self.waveform.has_timed_samples
        for widget in (self.region_mode_button,self.region_manual,self.spectrum.manual_area_button,
                       self.region_visible,self.region_start,self.region_end,
                       self.region_first,self.region_last,self.region_apply,self.region_show):
            widget.setEnabled(available)
        self.region_clear.setEnabled(self.waveform.region is not None)
        if not available:
            self._update_region_analysis_status()
            return
        region=self.waveform.region
        first,last=(region.trace_start+1,region.trace_stop) if region else (1,len(preview.samples))
        start,end=(region.time_start,region.time_end) if region else self.waveform.window
        for widget,value in ((self.region_first,first),(self.region_last,last)):
            widget.blockSignals(True)
            widget.setMaximum(len(preview.samples))
            widget.setValue(value)
            widget.blockSignals(False)
        for widget,value in ((self.region_start,start*1000),(self.region_end,end*1000)):
            widget.blockSignals(True);widget.setValue(value);widget.blockSignals(False)
        self._synced_region_controls = self._region_control_values()
        self._update_region_analysis_status()

    def _update_region_analysis_status(self):
        preview = self.waveform.preview
        if not self.waveform.has_timed_samples:
            message = 'Bölge analizi için örnek içeren bir kayıt seçin.'
            self.region_status.setText(message)
            self.region_status.setToolTip(message)
            return
        region = self.waveform.region
        report=self.spectrum.report()
        analysis=report.get('analysis') if report.get('mode')=='region' else None
        if region and analysis:
            text=(f"Grup {analysis['used_trace_count']}/{analysis['group_trace_count']} iz · "
                  f"Seçim {analysis['selected_trace_count']} iz · {analysis['samples_per_trace']} örnek/iz\n"
                  f"Δf {analysis['frequency_bin_spacing_hz']:.3g} Hz · "
                  f"ENBW {analysis['window_enbw_hz']:.3g} Hz · Nyquist {analysis['nyquist_hz']:.3g} Hz")
            if analysis['skipped_trace_count']:text+=f" · {analysis['skipped_trace_count']} iz analiz dışı"
            if preview.truncated_samples:text+=' · önizleme kesik'
            text+='\nTam örnekler · bağıl PSD · kalibrasyon yok'
        elif region and report.get('status') in ('choose_group', 'pending'):
            text = self.spectrum.caption.text()
        elif region and report.get('error'):
            text='Analiz yapılamadı: '+report['error']
        else:
            text = ('Manuel alan seç ile atışta bir kutu çizin veya iz ve zaman sınırlarını girin.\n'
                    'Spektrum yüklenmiş örneklerden hesaplanır.')
        self.region_status.setText(text)
        if analysis:
            first_ms = analysis['actual_time_start_s'] * 1000
            last_ms = analysis['actual_last_sample_time_s'] * 1000
            text += f'\nKullanılan örnek zamanları {first_ms:.6g}–{last_ms:.6g} ms'
        self.region_status.setToolTip(text)

    def on_region_changed(self,region):
        target = self.area_selection.target or self.area_selection.inferred_target()
        self.spectrum.set_region(region, analyze=region is None or target == 'spectrum' or self.spectrum.isVisible())
        shared_rectangle = None if region is not None and region.right_time_shift_s else region
        if hasattr(self, 'linear_noise_controls'):
            self.linear_noise_controls.sync_region(shared_rectangle)
        if getattr(self, 'fk_window', None) is not None:
            self.fk_window.set_region(shared_rectangle)
        self._sync_region_controls()
        if region is not None:
            target = self.area_selection.complete()
            if target != 'spectrum' and self.spectrum.isVisible():
                self.spectrum.refresh()
                self._sync_region_controls()
            if target == 'fk' and self.fk_window is not None:
                self.fk_window.analyze(True)
            elif target == 'linear':
                self.open_context('cizgisel')
            else:
                self.show_region_spectrum()

    def _region_control_values(self):
        return tuple(spin.value() for spin in (self.region_start,self.region_end,self.region_first,self.region_last))

    def apply_edited_region_controls(self):
        # Focus-out (including Esc/window close) also emits editingFinished.
        # Unedited fields must not recreate a cleared analysis rectangle.
        if self._region_control_values() != getattr(self,'_synced_region_controls',None):
            self.apply_region_controls()

    def begin_spectrum_area_selection(self):
        self.area_selection.begin('spectrum')

    def apply_region_controls(self):
        if not self.waveform.has_timed_samples:return
        region = self.waveform.region
        shift = region.right_time_shift_s if region is not None else 0.
        try:
            self.area_selection.publish(RegionSelection(self.region_start.value()/1000,
                self.region_end.value()/1000,self.region_first.value()-1,self.region_last.value(), shift), 'spectrum')
        except ValueError as error:
            self.region_status.setText('Seçim geçersiz: '+str(error))

    def select_visible_region(self):
        wave=self.waveform
        if not wave.has_timed_samples:return
        first=max(0,int(np.floor(wave.trace_window[0])))
        stop=min(len(wave.preview.samples),int(np.ceil(wave.trace_window[1])))
        self.area_selection.publish(RegionSelection(*wave.window, first, stop, include_time_end=True), 'spectrum')

    def show_region_spectrum(self):
        self.spectrum.scope.setCurrentIndex(self.spectrum.scope.findData('region'))
        self.spectrum.refresh()
        self.tabs.setCurrentWidget(self.spectrum)
        if self.details_button.isChecked():
            self.details_window.show_tool()
        else:
            self.details_button.setChecked(True)

    def _toggle_details_window(self, enabled):
        if enabled:
            self.details_window.show_tool()
        else:
            self.details_window.hide()

    def close_region_spectrum(self):
        """Close region tools and restore pan interaction while retaining the ROI."""
        self.region_mode_button.setChecked(False)
        self.details_button.setChecked(False)
        if self._context_open and self._context_key=='inceleme':self.close_context()

    def _preserve_view_for_layout(self,change):
        """UI geometry changes do not pick another time/trace window."""
        self._context_generation=getattr(self,'_context_generation',0)+1
        generation=self._context_generation
        wave=self.waveform
        wave.aspect_locked=False
        change()
        self.centralWidget().layout().activate()
        def restore():
            if self._closing or generation!=self._context_generation:return
            # Resizes were suspended. Any intervening viewport change belongs
            # to user input or a newly selected record; do not rewind it.
            wave.aspect_locked=self.aspect_lock.isChecked()
            wave.viewport_changed.emit()
        def settle_nested_layouts():
            if self._closing or generation!=self._context_generation:return
            # The window manager can deliver a resize after the root layout.
            # Keep the aspect lock suspended through that pass.
            QTimer.singleShot(0,restore)
        QTimer.singleShot(0,settle_nested_layouts)

    def open_context(self,key):
        if key not in ('sensorqc', 'dailyqc') and key not in self.context_pages:
            raise ValueError('Unknown context section')
        if self.area_selection.active:
            self.area_selection.cancel(show=True)
        if key in ('sensorqc', 'dailyqc'):
            self.close_context()
            self.show_sensor_qc(daily=key == 'dailyqc')
            return
        self._context_key=key
        self._context_open=True
        self.context_stack.setCurrentWidget(self.context_pages[key])
        self.context_title.setText('Atış listesi' if key=='liste' else self.context_pages[key].title)
        self.gain_info_button.setVisible(key=='kazanc')
        for button,value in ((self.settings_button,True),(self.list_button,key=='liste')):
            button.blockSignals(True)
            button.setChecked(value)
            button.blockSignals(False)
        self.context_sidebar.show_tool()

    def close_context(self):
        if not self._context_open:return
        self._context_open=False
        self.context_sidebar.hide()
        for button in (self.settings_button,self.list_button):
            button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(False)

    def pan_time(self, direction):
        lo,hi=self.waveform.window
        shift=(hi-lo)*.8*direction
        self.waveform.set_view(time_window=(lo+shift,hi+shift))

    def change_comparison_mode(self, _checked=False, *, purpose='raw_processed'):
        enabled=self.compare_button.isChecked()
        if enabled:
            self.comparison.purpose = purpose
            if self.comparison.needs_independent_scale and self.comparison.amplitude_mode == 'shared':
                self._set_comparison_scale('independent')
        self._comparison_generation=getattr(self,'_comparison_generation',0)+1
        generation=self._comparison_generation
        saved_view=(self.waveform.window,self.waveform.trace_window,
                    self.waveform.preview.record_uid if self.waveform.preview else None)
        if enabled and not self._last_comparison_enabled:
            self._single_view_settings=(self.normalization.currentIndex(),self.aspect_lock.isChecked())
            self.normalization.blockSignals(True)
            self.normalization.setCurrentIndex(0)
            self.normalization.blockSignals(False)
            self.aspect_lock.setChecked(False)
        self.comparison.set_enabled(enabled)
        if hasattr(self, 'processed_comparison_action'):
            with QSignalBlocker(self.processed_comparison_action):
                self.processed_comparison_action.setChecked(enabled and purpose == 'raw_processed')
        if not enabled and self._last_comparison_enabled:
            normalization,aspect=getattr(self,'_single_view_settings',(0,False))
            self.normalization.blockSignals(True)
            self.normalization.setCurrentIndex(normalization)
            self.normalization.blockSignals(False)
            # The single-panel geometry is delivered through Qt's layout
            # events. Restore its resize lock only after that first layout,
            # keeping the selected data window unchanged during the switch.
            self.aspect_lock.setChecked(False)
            if aspect:
                def restore_aspect():
                    if self._closing or generation!=self._comparison_generation:return
                    if self.waveform.preview and self.waveform.preview.record_uid==saved_view[2]:
                        self.waveform.set_view(saved_view[0],saved_view[1])
                    self.aspect_lock.setChecked(True)
                QTimer.singleShot(0,restore_aspect)
        self.normalization.setEnabled(False)
        self.aspect_lock.setEnabled(not enabled)
        self.single_trace_pitch.setEnabled(not enabled)
        self.amplitude_mode.setEnabled(enabled)
        self._last_comparison_enabled=enabled
        self.apply_display_controls()
        if enabled:
            if purpose == 'raw_processed':
                if self._context_open and self._context_key == 'inceleme':
                    self.close_context()
                if not self.focus_button.isChecked():
                    self.focus_button.setChecked(True)
                    self._comparison_fullscreen = True
            self.activateWindow()
            self.waveform.setFocus(Qt.FocusReason.OtherFocusReason)
        elif self._comparison_fullscreen:
            self.focus_button.setChecked(False)

    def _set_comparison_scale(self, mode):
        with QSignalBlocker(self.amplitude_mode):
            self.amplitude_mode.setCurrentIndex(self.amplitude_mode.findData(mode))
        self.comparison.set_amplitude_mode(mode)

    def change_amplitude_mode(self):
        if self.comparison.enabled and self.amplitude_mode.currentData()=='shared' and self.comparison.needs_independent_scale:
            self.amplitude_mode.blockSignals(True)
            self.amplitude_mode.setCurrentIndex(self.amplitude_mode.findData(self.comparison.amplitude_mode))
            self.amplitude_mode.blockSignals(False)
            self._gain_error('Seçili Gain yöntemi ayrı şekil ölçeğiyle karşılaştırılır.')
            return
        self.comparison.set_amplitude_mode(self.amplitude_mode.currentData())
        self.display_changed()

    def _filter_for_scope(self, recipe, intervals):
        issue = filter_sampling_error(recipe, intervals)
        stages = () if issue else recipe.spectral
        field, corners = None, None
        if len(stages) == 2:
            field = stages
        elif stages:
            if stages[0].mode == 'cosine':
                corners = stages[0].frequencies_hz
            else:
                field = stages[0]
        return (field, corners, recipe.center_dc, self.waveform.per_trace), issue

    def _sync_filter_scope(self):
        settings, self._filter_scope_error = self._filter_for_scope(
            self.filter_controls.applied, self.filter_controls.intervals())
        field, corners, center_dc, _ = settings
        wave = self.waveform
        wave.center_dc = center_dc
        wave.filter_chain = field if isinstance(field, tuple) else ()
        wave.field_filter = field if not wave.filter_chain else None
        wave.band_enabled = corners is not None
        if corners is not None:
            wave.band_corners = corners

    def _configure_filter_recipe(self, recipe):
        self.filter_controls.applied = recipe
        self._sync_filter_scope()
        self.filter_controls.set_draft(recipe)

    def apply_filter_recipe(self, recipe):
        try:
            validate_recipe(recipe)
            issue = filter_sampling_error(recipe, self.filter_controls.intervals())
            if issue:
                raise ValueError(issue)
        except ValueError as error:
            self.filter_controls.feedback.setText(str(error))
            return False
        self._configure_filter_recipe(recipe)
        self.apply_display_controls()
        self.raw_reference.discard()
        return True

    def toggle_raw_reference(self, enabled):
        return self.raw_reference.toggle(enabled)

    def band_off_dc_on(self, *_):
        return self.raw_reference.band_off_dc_on()

    def open_fk_filter(self):
        if self.fk_window is None:
            self.fk_window = FKWindow(self)
        self.fk_window.set_source(self.waveform.preview)
        self.fk_window.finish_drawing(show=False)
        self.fk_window.show_tool()

    def open_field_comparison(self):
        if self._applied_gain_method not in ('off', 'fixed'):
            message = 'Ortak ölçek için Gain panelinden Off veya Fixed Gain uygulayın.'
            self.filter_controls.feedback.setText(message)
            self.statusBar().showMessage(message, 6000)
            return
        self.amplitude_mode.setCurrentIndex(self.amplitude_mode.findData('shared'))
        with QSignalBlocker(self.compare_button):
            self.compare_button.setChecked(True)
        self.change_comparison_mode(purpose='filter_only')

    def open_processed_comparison(self, enabled=True):
        with QSignalBlocker(self.compare_button):
            self.compare_button.setChecked(enabled)
        self.change_comparison_mode()

    def show_raw_spectrum(self):
        self.spectrum.scope.setCurrentIndex(self.spectrum.scope.findData('raw_trace'))
        self.tabs.setCurrentWidget(self.spectrum)
        if self.details_button.isChecked():
            self.details_window.show_tool()
        else:
            self.details_button.setChecked(True)

    def _gain_error(self, text):
        if hasattr(self,'gain_controls'):
            self.gain_controls.set_error(text)
        self.statusBar().showMessage(text)

    def apply_gain_settings(self, parameters, *, fixed_factor=1., method=None):
        """One method replaces the previous recipe in one renderer transaction."""
        previous_method=self._applied_gain_method
        changed_scale = False
        try:
            method=validate_selection(parameters,fixed_factor,method)
            interactive = self.comparison.purpose == 'raw_processed'
            needs_independent = parameters.varying or method == 'legacy_trace'
            if self.comparison.enabled and interactive and needs_independent and self.comparison.amplitude_mode == 'shared':
                self._set_comparison_scale('independent')
                changed_scale = True
            if parameters.varying and self.comparison.enabled and self.comparison.amplitude_mode=='shared':
                raise ValueError('İnceleme bölümünde ayrı şekil ölçeğini seçin veya karşılaştırmayı kapatın.')
            if method=='legacy_trace' and self.comparison.enabled and not interactive:
                raise ValueError('Per-Trace P98 (Legacy) için önce filtre karşılaştırmasını kapatın.')
            self._applied_gain_method=method
            self.waveform.set_gain_state(parameters,fixed_factor,per_trace=method=='legacy_trace',selection_method=method)
        except ValueError as error:
            self._applied_gain_method=previous_method
            if changed_scale:
                self._set_comparison_scale('shared')
            self._gain_error(str(error))
            return False
        if changed_scale:
            self.statusBar().showMessage('Gain uygulandı · Karşılaştırmada ayrı şekil ölçeği kullanılıyor.', 5000)
        self.normalization.blockSignals(True)
        self.normalization.setCurrentIndex(self.normalization.findData('trace' if method=='legacy_trace' else 'global'))
        self.normalization.blockSignals(False)
        self.reference_lock.setEnabled(method!='legacy_trace')
        if hasattr(self,'gain_controls'):
            self.gain_controls.set_parameters(parameters,fixed_factor=fixed_factor,method=method)
            self.gain_controls.refresh_status(self.waveform.gain_status)
        self.raw_reference.discard()
        return True

    def reset_gain_settings(self):
        if self.apply_gain_settings(GainParameters(),method='off'):
            self.gain_controls.set_parameters(GainParameters(),fixed_factor=1.,method='off',reset=True)
            self.gain_controls.refresh_status(self.waveform.gain_status)

    def change_reference_lock(self, enabled):
        if hasattr(self,'waveform'):
            self.waveform.set_reference_locked(enabled)
            self.raw_reference.discard()

    def change_trace_page(self, direction):
        preview=self.waveform.preview
        if not preview or not preview.samples or self.all_traces_action.isChecked():
            return
        if direction>0:
            start=preview.trace_start+len(preview.samples)
            if start>=preview.total_traces:
                return
            self._page_history.append(preview.trace_start)
        else:
            start=self._page_history.pop() if self._page_history else self.previous_trace_page_start(preview)
            if start == preview.trace_start:
                return
        self.load_trace_page(start)

    def previous_trace_page_start(self, preview):
        # A short tail page does not measure the previous page's capacity.
        return self.trace_page_start_before(preview.trace_start)

    def trace_page_start_before(self, stop, max_traces=None):
        limits = self.trace_page_limits()
        count = limits.preview_traces if max_traces is None else min(limits.preview_traces, max_traces)
        start = stop
        remaining = limits.preview_bytes // np.dtype(np.float64).itemsize
        for trace in reversed(self._scope_traces[max(0, stop - count):stop]):
            samples = min(trace.nsamples, limits.preview_samples)
            if samples > remaining:
                break
            start -= 1
            remaining -= samples
        return start

    def trace_page_limits(self):
        if self.all_traces_action.isChecked() or (self._all_traces_on_load and not self._all_traces_available):
            return ALL_TRACES_PREVIEW_LIMITS
        return DISPLAY_PREVIEW_LIMITS

    def sync_trace_page_controls(self, preview=None, label='İz sayfası —'):
        self.trace_page_info.setText(label)
        self.trace_page_info.setToolTip(label)
        self.all_traces_action.setEnabled(bool(preview and self._all_traces_available))
        self.all_traces_action.setToolTip(
            'Seçili kapsamdaki uygun izleri tek önizlemede yükler. Görünür iz alanı ekrandaki genişliği ayarlar.'
            if self._all_traces_available else
            f'Tek görünüm en çok {ALL_TRACES_PREVIEW_LIMITS.preview_traces:,} iz ve 128 MiB örnek yükler. Daha geniş kapsam sayfalara bölünür.')
        paged = preview if not self.all_traces_action.isChecked() else None
        self.page_previous.setEnabled(bool(paged and paged.trace_start > 0))
        self.page_next.setEnabled(bool(paged and paged.trace_start + len(paged.samples) < paged.total_traces))
        with QSignalBlocker(self.page_start):
            if preview:
                self.page_start.setRange(1, max(1, preview.total_traces))
                self.page_start.setValue(preview.trace_start + 1)
            self.page_start.setEnabled(bool(paged and paged.total_traces > 1))

    def set_all_trace_drawing(self, enabled):
        mode = 'density' if enabled and not self._display_mode_manual else self._detail_display_mode
        with QSignalBlocker(self.display_mode):
            self.display_mode.setCurrentIndex(self.display_mode.findData(mode))
        if mode == 'auto':
            mode = self._automatic_drawing()
        if self.waveform.mode != mode:
            self.waveform.set_mode(mode)

    def _automatic_drawing(self):
        wave = self.waveform
        left, right = wave.trace_window
        return automatic_drawing(wave.width(), wave.devicePixelRatioF(), right - left)

    def _overview_recipe(self):
        recipe = self.waveform.render_recipe()
        recipe['auto_display'] = self.display_mode.currentData() == 'auto'
        return recipe

    def choose_display_mode(self, _index=None):
        if not hasattr(self, 'waveform'):
            return
        mode = self.display_mode.currentData()
        self._detail_display_mode = mode
        self._display_mode_manual = True
        if mode == 'auto':
            mode = self._automatic_drawing()
        if self.waveform.mode != mode:
            self.waveform.set_mode(mode)
        self.sync_viewport()

    def toggle_all_traces(self, enabled):
        if not self.selected or not self._all_traces_available:
            return
        if self._all_traces_wide:
            self.set_all_trace_drawing(enabled)
        self.load_trace_page(0 if enabled else self._page_start)

    def jump_to_trace(self):
        preview = self.waveform.preview
        start = self.page_start.value() - 1
        if preview and not self.all_traces_action.isChecked() and start != preview.trace_start:
            self.load_trace_page(start, reset_history=True)

    def load_trace_page(self, start, *, reset_history=False, trace_window=None):
        entry=self.selected
        if not entry:
            return
        self._trace_pan_window = trace_window
        if reset_history:
            self._page_history=[]
        self._reset_page_horizontal=True
        if not self.all_traces_action.isChecked():
            self._page_start=start
        self.sync_trace_page_controls(label='İz sayfası okunuyor…')
        self.waveform.set_message('Ardışık kanal sayfası okunuyor…')
        self.request_record_preview(entry, start)

    def change_density_colors(self):
        name = self.density_colors.currentData()
        for wave in (self.waveform, self.raw_waveform):
            wave.set_density_palette(name)

    def change_receiver_lines(self, *, line_page=None, keep_trace_width=False):
        if not self.selected or len(self._record_lines) < 2:
            return
        if line_page is None:
            first = self.line_start.value() - 1
            self._set_line_pages(first)
            end = first + self.line_count.value()
        else:
            first = self._line_page_starts[line_page]
            next_page = line_page + 1
            end = (self._line_page_starts[next_page] if next_page < len(self._line_page_starts)
                   else len(self._record_lines))
            with QSignalBlocker(self.line_start):
                self.line_start.setValue(first + 1)
        lines = self._record_lines[first:end]
        scope = None if len(lines) == len(self._record_lines) else lines
        if scope == self._receiver_lines and scope == self._selected_line_ids:
            self.sync_trace_navigator()
            return
        self._selected_line_ids = scope
        self._receiver_lines = scope
        self._scope_traces = self._record_traces
        if scope is not None:
            selected = frozenset(scope)
            self._scope_traces = [trace for trace in self._record_traces if trace.receiver_line in selected]
        self.update_line_info()
        self.configure_trace_scope()
        wave = self.waveform
        trace_window = self._trace_pan_window if keep_trace_width else None
        if wave.has_timed_samples:
            self._line_time_window = wave.window
            width = wave.trace_window[1] - wave.trace_window[0]
            if keep_trace_width and width < len(wave.preview.samples):
                trace_window = (0., width)
        self.load_trace_page(0, reset_history=True, trace_window=trace_window)
        self.sync_trace_navigator()

    def _set_line_pages(self, first):
        size = self.line_count.value()
        remainder = first % size
        # Keep a manually chosen start on the same grid when navigating backwards and forwards.
        leading = (0,) if remainder else ()
        self._line_page_starts = leading + tuple(range(remainder, len(self._record_lines), size))

    def _line_scope(self, available):
        if self._selected_line_ids is None:
            return None
        available = frozenset(available)
        return tuple(line for line in self._selected_line_ids if line in available)

    def _restore_line_selection(self):
        self._receiver_lines = self._line_scope(self._record_lines)
        self._scope_traces = (self._record_traces if self._receiver_lines is None else
                              [trace for trace in self._record_traces if trace.receiver_line in self._receiver_lines])
        first = self._record_lines.index(self._receiver_lines[0]) if self._receiver_lines else 0
        count = len(self._record_lines) if self._receiver_lines is None else len(self._receiver_lines)
        maximum = max(1, len(self._record_lines))
        for spin, value in ((self.line_start, first + 1), (self.line_count, max(1, count))):
            with QSignalBlocker(spin):
                spin.setRange(1, maximum)
                spin.setValue(value)
                spin.setEnabled(len(self._record_lines) > 1)
        if self._receiver_lines:
            self._set_line_pages(first)
        else:
            self._line_page_starts = ()

    def show_all_receiver_lines(self):
        if self._selected_line_ids is None:
            return
        self._selected_line_ids = None
        if self.selected is not None:
            self._restore_line_selection()
            self.update_line_info()
            self.configure_trace_scope()
            self.load_trace_page(0, reset_history=True)
            self.sync_trace_navigator()

    def update_line_info(self):
        self.all_lines_button.setEnabled(self.selected is not None and self._selected_line_ids is not None)
        if self._selected_line_ids is not None:
            shown = self._receiver_lines or ()
            missing = tuple(line for line in self._selected_line_ids if line not in shown)
            text = 'Seçili hat: ' + (', '.join(f'{line:.12g}' for line in shown) if shown else 'bu atışta yok')
            text += f' · {len(self._scope_traces)}/{len(self._record_traces)} iz'
            if missing:
                text += ' · Bulunmayan: ' + ', '.join(f'{line:.12g}' for line in missing)
            self.line_info.setText(text)
            self.line_info.setToolTip(text + '\nSeçim gerçek hat numaralarıyla korunur. Alanları değiştirince yeni ardışık hat aralığı seçilir.')
            return
        if not self._record_lines:
            self.line_info.setText('Başlıklarda doğrulanmış alıcı hattı yok.')
            return
        shown = self._receiver_lines or self._record_lines
        first, last = (f'{line:.12g}' for line in (shown[0], shown[-1]))
        text = f'{len(shown)}/{len(self._record_lines)} hat · {first}' + (f'–{last}' if first != last else '')
        if self._receiver_lines is not None:
            text += f' · {len(self._scope_traces)}/{len(self._record_traces)} iz'
        else:
            unassigned = sum(trace.receiver_line is None for trace in self._record_traces)
            if unassigned:
                text += f' · {unassigned} izde hat yok'
        self.line_info.setText(text)
        self.line_info.setToolTip(text)

    def processing_scope_text(self):
        if self.selected is None:
            return ''
        preview = self.waveform.preview
        lines = self._record_lines if self._receiver_lines is None else self._receiver_lines
        total = len(self._scope_traces)
        count = f'{total:,}'.replace(',', '.')
        parts = ['İşlem kapsamı', f'{count} iz']
        if lines:
            parts.insert(1, f'{len(lines)} alıcı hattı')
        if preview is not None and len(preview.samples) < total:
            parts.append(f'bu sayfada {len(preview.samples):,} iz'.replace(',', '.'))
        return ' · '.join(parts)

    def configure_trace_scope(self):
        limits = ALL_TRACES_PREVIEW_LIMITS
        traces = self._scope_traces
        self._scope_intervals = sampling_intervals(traces)
        self._scope_line_starts = tuple(index for index, trace in enumerate(traces)
                                        if trace.receiver_line is not None and
                                        (index == 0 or trace.receiver_line != traces[index - 1].receiver_line))
        self._sync_filter_scope()
        self._all_traces_wide = len(traces) > DISPLAY_PREVIEW_LIMITS.preview_traces
        self._all_traces_available = (0 < len(traces) <= limits.preview_traces
                                     and all(trace.nsamples <= limits.preview_samples for trace in traces)
                                     and sum(trace.nsamples for trace in traces) * 8 <= limits.preview_bytes)
        with QSignalBlocker(self.all_traces_action):
            self.all_traces_action.setChecked(self._all_traces_on_load and self._all_traces_available)
        self.set_all_trace_drawing(self._all_traces_wide and self._all_traces_on_load)

    def preview_key(self, entry, limits, start, lines):
        return entry.uid, self.reader_profile.currentData(), limits, start, lines

    def preview_reader(self, entry, key, cancel, *, active_settings=None):
        _, _, limits, start, lines = key
        page = self._preview_cache.get(key)
        if page is not None:
            self._preview_cache.move_to_end(key)
        preview = page[0] if page is not None else None
        if active_settings is None:
            active_settings = self.waveform._native_settings()
        raw_settings = (self.raw_waveform.spectral_settings, None, self.comparison.left_center_dc, False)
        active_saved = self.waveform.prepared_native(preview, active_settings)
        raw_saved = self.raw_waveform.prepared_native(preview, raw_settings)
        gain_options = ((self.waveform.gain_parameters, self.waveform.gain)
                        if self.waveform.gain_active else None)
        context = (self.reader_profile.currentData(), entry.revision, entry.format_code, str(Path(entry.path).parent))
        reference_state = self.waveform.reference_locked, self.waveform.reference_signature, self.waveform.reference_scale
        recipe = (self._overview_recipe() if self.all_traces_action.isChecked()
                  and not self.comparison.enabled and not self._fullscreen_on_load else None)
        saved_frames = self.waveform.prepared_frames(preview)
        gain_saved = None
        if active_saved is not None and gain_options is not None:
            parameters, fixed = gain_options
            scale, usable = prepared_reference(preview, active_saved, active_settings, context, *reference_state)
            gain_key = (active_settings, scale, usable, fixed, parameters)
            gain_saved = self.waveform.prepared_gain(preview, gain_key)

        def read():
            if cancel.is_set():
                raise InterruptedError('Önizleme iptal edildi.')
            if page is None:
                loaded = read_preview(entry, limits=limits, cancel=cancel, trace_start=start, receiver_lines=lines)
                samples = sum(array.size for array in loaded.samples)
                invalid = sum(array.size - int(np.count_nonzero(np.isfinite(array))) for array in loaded.samples)
                zero_traces = sum(bool(array.size == trace.nsamples and not np.any(array))
                                  for trace, array in zip(loaded.traces, loaded.samples))
                loaded_page = loaded, header_hex(entry), samples, invalid, zero_traces
            else:
                loaded_page = page
                loaded = preview
            active = active_saved or prepare_native_display(loaded, active_settings, cancel=cancel)
            reference = prepared_reference(loaded, active, active_settings, context, *reference_state)
            raw = raw_saved
            if raw is None:
                raw = active if active_settings == raw_settings else prepare_native_display(loaded, raw_settings, cancel=cancel)
            gained = gain_saved
            if gained is None and gain_options is not None and loaded.samples and not cancel.is_set():
                parameters, fixed = gain_options
                positions = tuple(j for j, (trace, values) in enumerate(zip(loaded.traces, loaded.samples))
                                  if trace.timing_known and values.size)
                if positions:
                    try:
                        report, normalized = prepare_page_gain(loaded, active.samples, active.centers, reference[0],
                                                               reference[1], parameters, fixed, positions, cancel=cancel)
                    except ValueError:
                        # The viewer reports an incompatible gain as an overlay on the loaded shot.
                        pass
                    else:
                        gain_key = (active_settings, reference[0], reference[1], fixed, parameters)
                        gained = gain_key, report, normalized
            frame = prepare_overview_frame(loaded, active, active_settings, gained, reference, recipe,
                                           cancel=cancel, saved=saved_frames)
            if cancel.is_set():
                raise InterruptedError('Önizleme iptal edildi.')
            if fingerprint(Path(entry.path)) != entry.fingerprint:
                raise SegdError('SourceChanged', 'Kaynak değişti; dosyayı yeniden tarayın.')
            return loaded_page, (active_settings, active), (raw_settings, raw), gained, frame

        return read

    def request_record_preview(self, entry, start):
        self._shot_play_timer.stop()
        self.area_selection.cancel(show=True)
        if self.fk_window is not None:
            self.fk_window.set_source(None)
        self.linear_noise_controls.set_source(None)
        self._prefetch_timer.stop()
        self._prefetch_attempted.clear()
        previous = self._cancels.get(self._preview_token)
        if previous is not None:
            previous.set()
        key = self.preview_key(entry, self.trace_page_limits(), start, self._receiver_lines)
        self._preview_key = key
        if (self._prefetch is not None and self._prefetch[1] == key
                and self._prefetch_settings == self._preparation_signature()):
            token, _, cancel = self._prefetch
            if not cancel.is_set():
                self._preview_token = token
                return
        self.cancel_prefetch()
        cancel = Event()
        read = self.preview_reader(entry, key, cancel)
        self._token += 1
        self._preview_token = self._token
        self._submit(self._token, read, self._preview_result, cancel)

    def cancel_prefetch(self):
        self._prefetch_timer.stop()
        if self._prefetch is not None:
            self._prefetch[2].set()
            self._prefetch = None

    def _preparation_signature(self):
        return (self.waveform._native_settings(), self.filter_controls.applied,
                self.raw_waveform.spectral_settings, self.comparison.left_center_dc,
                self._selected_line_ids,
                self.waveform.gain_parameters, self.waveform.gain, self.waveform.reference_locked,
                self.waveform.reference_signature if self.waveform.reference_locked else None,
                self.waveform.reference_scale if self.waveform.reference_locked else None,
                self.display_mode.currentData() == 'auto', self.waveform.mode,
                self.waveform.density_palette, self.waveform.clip,
                self.waveform.display_amplitude_factor,
                self.waveform.width(), self.waveform.height(), self.waveform.devicePixelRatioF(),
                self.waveform.font().key())

    def _prepared_page_complete(self, page, entry, settings=None):
        preview = page[0]
        if settings is None:
            settings = self.waveform._native_settings()
        active = self.waveform.prepared_native(preview, settings)
        if active is None:
            return False
        context = (self.reader_profile.currentData(), entry.revision, entry.format_code, str(Path(entry.path).parent))
        reference = prepared_reference(preview, active, settings, context, self.waveform.reference_locked,
                                       self.waveform.reference_signature, self.waveform.reference_scale)
        gain = None
        if self.waveform.gain_active:
            key = (settings, *reference, self.waveform.gain, self.waveform.gain_parameters)
            gain = self.waveform.prepared_gain(preview, key)
            if gain is None:
                return False
        if not self.comparison.enabled and not self._fullscreen_on_load:
            key = overview_frame_key(preview, active, settings, gain, reference, self._overview_recipe())
            if key is not None:
                return key in self.waveform.prepared_frames(preview)
        return True

    def _submit_spectrum_analysis(self, compute, receive, cancel):
        self._token += 1
        self._submit(self._token, compute, receive, cancel, background=True)

    def _request_viewport_frame(self, wave):
        if self._closing or not wave.isVisible():
            return
        job = self._viewport_jobs.get(wave)
        if job:
            _, preview, key, cancel = job
            if not cancel.is_set() and wave.preview is preview and wave.render_key() == key:
                return
            cancel.set()
        self._viewport_requests.add(wave)
        if not self._viewport_timer.isActive():
            self._viewport_timer.start()

    def _start_viewport_frames(self):
        for wave in tuple(self._viewport_requests):
            if wave in self._viewport_jobs:
                continue
            self._viewport_requests.discard(wave)
            if self._closing or not wave.isVisible() or not wave.frame_pending():
                continue
            state = capture_viewport(wave)
            key = wave.render_key()
            if state is None:
                wave.use_sync_frame(key)
                continue
            self._token += 1
            cancel = Event()
            self._viewport_jobs[wave] = self._token, wave.preview, key, cancel
            # A wave has at most one active viewport job, even during cancellation.
            state._geometry_cache = wave._worker_geometry
            self._submit(self._token, lambda state=state, cancel=cancel: prepare_viewport_frame(
                state, cancel=cancel), self._viewport_frame_ready, cancel)

    def _viewport_frame_ready(self, payload):
        token, frame, error = payload
        wave = next((wave for wave, job in self._viewport_jobs.items() if job[0] == token), None)
        if wave is None:
            return
        _, preview, key, cancel = self._viewport_jobs.pop(wave)
        if not self._closing and not cancel.is_set() and preview is wave.preview and key == wave.render_key():
            if not error and frame is not None and frame[0] == key:
                wave.remember_frame(preview, frame)
                wave._render_frame = frame
                wave.update()
            else:
                wave.use_sync_frame(key)
        if self._viewport_requests and not self._viewport_timer.isActive() and not self._closing:
            self._viewport_timer.start()

    def prefetch_neighbor(self):
        if (self._closing or self._workers or self._prefetch is not None or not self._all_traces_on_load
                or not self.all_traces_action.isChecked()):
            return
        row = self.table.currentRow()
        if row < 0:
            return
        signature = self._preparation_signature()
        if self._prefetch_cycle_signature != signature:
            self._prefetch_attempted.clear()
            self._prefetch_cycle_signature = signature
        limits = ALL_TRACES_PREVIEW_LIMITS
        # One low-priority worker at a time. Prefer the next two visible
        # shots in the direction of travel. Fill an unused slot going back.
        free = _available_memory()
        if free is not None and free < 512 * 1024**2:
            return
        slots = 2 if free is None or free >= 2 * 1024**3 else 1
        direction = 1 if self.shot_play_button.isChecked() else self._navigation_direction
        neighbors = []
        for step in (direction, -direction):
            neighbor = row
            while len(neighbors) < slots:
                neighbor = self._visible_record_row(step, neighbor, shots_only=True)
                if neighbor is None:
                    break
                neighbors.append(neighbor)
        # Never evict the nearer prepared shot just to prepare a farther one.
        current = self.waveform.preview
        raw_bytes = sum(a.nbytes for a in current.samples) if current is not None else 0
        processed_bytes = self._prepared_size(raw_bytes, self.waveform._native_settings())
        for neighbor in neighbors:
            entry = self.entries[neighbor]
            traces = eligible_traces(entry)
            scope = self._line_scope(trace.receiver_line for trace in traces if trace.receiver_line is not None)
            if scope is not None:
                traces = [trace for trace in traces if trace.receiver_line in scope]
            size = sum(trace.nsamples for trace in traces) * 8
            if (not 0 < len(traces) <= limits.preview_traces
                    or any(trace.nsamples > limits.preview_samples for trace in traces)
                    or size > _PREFETCH_SOURCE_BYTES):
                continue
            key = self.preview_key(entry, limits, 0, scope)
            settings, _ = self._filter_for_scope(self.filter_controls.applied, sampling_intervals(traces))
            raw_bytes += size
            processed_bytes += self._prepared_size(size, settings)
            if (raw_bytes > _PREVIEW_CACHE_BYTES or processed_bytes > self.waveform._display_cache.byte_limit
                    or key in self._prefetch_attempted):
                continue
            page = self._preview_cache.get(key)
            if page is not None and self._prepared_page_complete(page, entry, settings):
                continue
            self._prefetch_attempted.add(key)
            break
        else:
            return
        cancel = Event()
        self._token += 1
        self._prefetch = self._token, key, cancel
        self._prefetch_settings = signature
        reader = self.preview_reader(entry, key, cancel, active_settings=settings)
        self._submit(self._token, reader, self.prefetch_ready, cancel, background=True)

    def _prepared_size(self, size, settings):
        spectral, corners, _, _ = settings
        # Native data borrow raw samples unless filtered. SOS adds byte flags.
        return (size * (int(self.waveform.gain_active) + int(spectral is not None or corners is not None))
                + (size // 8 if spectral is not None else 0))

    def prefetch_ready(self, payload):
        token, result, error = payload
        if self._closing or self._prefetch is None or self._prefetch[0] != token:
            return
        _, key, cancel = self._prefetch
        self._prefetch = None
        if cancel.is_set():
            return
        if token == self._preview_token:
            self._preview_result(payload)
        elif not error:
            page, active, raw, gain, frame = result
            preview = page[0]
            self.remember_preview_page(key, page)
            self.waveform.remember_native(preview, *active)
            self.raw_waveform.remember_native(preview, *raw)
            if gain is not None:
                self.waveform.remember_gain(preview, gain)
            self.waveform.remember_frame(preview, frame)

    def set_focus_view(self, enabled):
        # An explicit F11 / Esc choice supersedes the temporary inspection mode.
        self._comparison_fullscreen = False
        self._preserve_view_for_layout(lambda:self._set_focus_window(enabled))

    def _set_focus_window(self, enabled):
        if enabled:
            self._window_geometry = self.saveGeometry()
            self._window_size,self._window_position = self.size(),self.pos()
            self._window_state = self.windowState()
            self.showFullScreen()
        else:
            self.showNormal()
            if hasattr(self,'_window_geometry'):
                self.restoreGeometry(self._window_geometry)
                if not self._window_state & Qt.WindowState.WindowMaximized:
                    self.resize(self._window_size)
                    self.move(self._window_position)
        self.focus_button.setText('Pencereye dön · F11' if enabled else 'Tam ekran · F11')
        self.focus_button.setToolTip('F11: tam ekranı aç/kapat · Esc: etkin araç penceresini kapat veya ana pencerede tam ekrandan çık.')

    def create_trace_navigator(self):
        navigator = QWidget(objectName='shotTraceNavigator')
        navigator.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        row = QHBoxLayout(navigator)
        row.setContentsMargins(10, 2, 10, 2)
        row.setSpacing(8)
        count_label = QLabel('Görünür iz')
        self.trace_count = QSpinBox()
        self.trace_count.setRange(1, 1)
        self.trace_count.setFixedWidth(74)
        self.trace_count.setKeyboardTracking(False)
        self.trace_count.setEnabled(False)
        self.trace_count.setAccessibleName('Görünür iz sayısı')
        self.trace_count.setToolTip('Yatay görünümde kaç iz hücresinin yer alacağını belirler.')
        self.trace_count.valueChanged.connect(self.change_trace_count)
        count_label.setBuddy(self.trace_count)
        self.trace_scroll = QScrollBar(Qt.Orientation.Horizontal, objectName='shotTraceScroll')
        self.trace_scroll.setRange(0, 0)
        self.trace_scroll.setEnabled(False)
        self.trace_scroll.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.trace_scroll.valueChanged.connect(self.scroll_traces)
        self.trace_range = QLabel('—', objectName='hint')
        self.trace_range.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.trace_range.setAccessibleName('Görünen iz aralığı')
        self.trace_range.setToolTip('Seçili alıcı hatları içindeki görünür iz sırası ve toplam iz sayısı.')
        row.addWidget(count_label)
        row.addWidget(self.trace_count)
        row.addWidget(self.trace_scroll, 1)
        row.addWidget(self.trace_range)
        return navigator

    def change_time_start(self, start):
        if hasattr(self,'waveform'):
            lo,hi=self.waveform.window
            self.waveform.set_view(time_window=(start,start+hi-lo))

    def change_time_span(self, span):
        if hasattr(self,'waveform'):
            lo = self.waveform.window[0]
            self.waveform.set_view(time_window=(lo,lo+span))

    def change_trace_count(self, count):
        if self.waveform.has_timed_samples:
            first = round(self.waveform.trace_window[0])
            self.waveform.set_view(trace_window=(first, first + count))

    def scroll_time(self, value):
        wave = self.waveform
        span = wave.window[1] - wave.window[0]
        available = max(0., wave.extent[1] - wave.extent[0] - span)
        start = wave.extent[0] + value / 100000. * available
        wave.set_view(time_window=(start, start + span))

    def pan_trace_page(self, direction):
        scroll = self.trace_scroll
        if len(self._line_page_starts) > 1:
            scroll.setValue(scroll.value() + direction)
            return
        if not self.waveform.has_timed_samples:
            return
        if not scroll.isEnabled():
            self.statusBar().showMessage('Tüm izler ekranda. Yatay gezinmek için Görünür iz sayısını azaltın.', 4000)
            return
        start = scroll.value()
        target = start + direction * scroll.pageStep()
        if len(self._record_lines) > 1:
            boundaries = self._scope_line_starts
            index = bisect_left(boundaries, start) - 1 if direction < 0 else bisect_right(boundaries, start)
            if 0 <= index < len(boundaries):
                target = boundaries[index]
        scroll.setValue(target)

    def scroll_traces(self, value):
        if len(self._line_page_starts) > 1:
            self.change_receiver_lines(line_page=value, keep_trace_width=True)
            return
        wave = self.waveform
        preview = wave.preview
        if not wave.has_timed_samples:
            return
        span = wave.trace_window[1] - wave.trace_window[0]
        start = min(float(value), preview.total_traces - span)
        stop = min(float(preview.total_traces), start + span)
        offset = preview.trace_start
        loaded = len(preview.samples)
        if offset <= start and stop <= offset + loaded + 1e-9:
            wave.set_view(trace_window=(start - offset, stop - offset))
            return
        first, end = floor(start), ceil(stop - 1e-9)
        count = end - first
        # Allow some left-side overlap so reversing direction need not reload.
        overlap = max(0, (loaded - count) // 2)
        page_start = self.trace_page_start_before(end, count + overlap)
        self.load_trace_page(page_start, reset_history=True, trace_window=(start, stop))

    def sync_trace_navigator(self):
        wave = self.waveform
        preview = wave.preview
        scroll = self.trace_scroll
        line_paging = len(self._line_page_starts) > 1
        scroll.setAccessibleName('Yatay hat grubu kaydırma' if line_paging else 'Yatay iz kaydırma')
        scroll.setToolTip('Hat grupları arasında sürükleyin. Oklar bir hat grubu ilerler.' if line_paging
                          else 'İzler boyunca kaydırın. Sağ ve sol ok bir iz ilerler.')
        if line_paging:
            page = bisect_left(self._line_page_starts, self.line_start.value() - 1)
            with QSignalBlocker(scroll):
                scroll.setTracking(False)
                scroll.setRange(0, len(self._line_page_starts) - 1)
                scroll.setSingleStep(1)
                scroll.setPageStep(1)
                if not scroll.isSliderDown():
                    scroll.setValue(page)
                scroll.setEnabled(True)
        if not wave.has_timed_samples:
            self.trace_count.setEnabled(False)
            if not line_paging:
                scroll.setEnabled(False)
            self.trace_range.setText('İzler okunuyor…' if self._trace_pan_window is not None else '—')
            return ''
        left, right = wave.trace_window
        span = right - left
        offset = preview.trace_start
        loaded = len(preview.samples)
        total = preview.total_traces
        maximum = ceil(total - span - 1e-9)
        position = maximum if offset + right >= total - 1e-9 else round(offset + left)
        with QSignalBlocker(self.trace_count), QSignalBlocker(scroll):
            self.trace_count.setEnabled(True)
            self.trace_count.setMaximum(loaded)
            self.trace_count.setValue(round(span))
            if not line_paging:
                scroll.setTracking(loaded == total)
                scroll.setRange(0, maximum)
                scroll.setSingleStep(1)
                scroll.setPageStep(round(span))
                scroll.setValue(position)
                scroll.setEnabled(maximum > 0)
        first = offset + floor(left + 1e-9) + 1
        last = offset + ceil(right - 1e-9)
        limit = f'{total:,}–{total:,} / {total:,}'.replace(',', '.')
        metrics = self.trace_range.fontMetrics()
        self.trace_range.setFixedWidth(max(metrics.horizontalAdvance(limit),
                                           metrics.horizontalAdvance('İzler okunuyor…')) + 4)
        text = f'{first:,}–{last:,} / {total:,}'.replace(',', '.')
        self.trace_range.setText(text)
        return text

    def _sync_raw_tab_viewport(self):
        if self.comparison.active_tab == 'raw' and self.raw_waveform.preview is self.waveform.preview:
            self.sync_viewport()

    def sync_viewport(self):
        if not hasattr(self,'viewport_info') or not self.waveform.preview:
            return
        if self.display_mode.currentData() == 'auto':
            resolved = self._automatic_drawing()
            if self.waveform.mode != resolved:
                self.waveform.set_mode(resolved)
        wave = self.comparison.active_waveform
        trace_range = self.sync_trace_navigator()
        limited = f' · ZAMAN KISITLI: {_TRUNCATED_PREVIEW}' if wave.preview.truncated_samples else ''
        if not wave.has_timed_samples:
            self.viewport_info.setText('Başlangıç zamanı bilinen iz yok.' + limited)
            self.viewport_info.setToolTip(self.viewport_info.text())
            return
        report = wave.viewport_report()
        span = wave.window[1] - wave.window[0]
        for widget, value in ((self.time_start, wave.window[0]), (self.time_span, span)):
            with QSignalBlocker(widget):
                widget.setValue(value)
        available = wave.extent[1] - wave.extent[0] - span
        with QSignalBlocker(self.time_scroll):
            scroll = self.time_scroll
            scroll.setRange(0, 100000 if available > 1e-10 else 0)
            scroll.setPageStep(min(1000000000, max(1, round(100000 * span / max(available, 1e-10)))))
            scroll.setSingleStep(min(100000, max(1, round(2000 * span / max(available, 1e-10)))))
            scroll.setValue(round(100000 * (wave.window[0] - wave.extent[0]) / available) if available > 1e-10 else 0)
        untimed = len(wave.display_status.get('untimed_trace_positions', ()))
        self.viewport_info.setText(f'{wave.window[0]*1000:.2f}–{wave.window[1]*1000:.2f} ms · '
            f'Kanallar {trace_range}'
            + (f' · {untimed} izde zaman bilinmiyor' if untimed else '')
            + limited
            + f' · {report["logical_pixels_per_second"]:.0f} px/s · 4 px/çevrim: {report["four_pixels_per_cycle_hz"]:.0f} Hz'
            + (' · GENEL BAKIŞ: faz/polarite için yakınlaştırın' if report['samples_per_logical_pixel']>2 or wave.mode=='density' else '')
            + (' · Oran: veri sınırında' if report['aspect_limited'] else '')
            + ' · PgUp/PgDn · hat/iz')
        self.viewport_info.setToolTip(f'{self.viewport_info.text()}\n{_WHEEL_ZOOM_HINT}\n'
                                     'Grafik odaktayken PgUp/PgDn hatlar veya izler boyunca ilerler.\n'
                                     'Shift+PgUp/PgDn zamanı kaydırır.')

    def apply_display_controls(self):
        if not hasattr(self,'waveform'):
            return
        expected='trace' if self._applied_gain_method=='legacy_trace' else 'global'
        if self.normalization.currentData()!=expected:
            self.normalization.blockSignals(True)
            self.normalization.setCurrentIndex(self.normalization.findData(expected))
            self.normalization.blockSignals(False)
        self.waveform.per_trace=self._applied_gain_method=='legacy_trace'
        self.reference_lock.setEnabled(not self.waveform.per_trace)
        self.waveform.reference_locked=self.reference_lock.isChecked()
        mode = self.display_mode.currentData()
        self.waveform.mode = self._automatic_drawing() if mode == 'auto' else mode
        self.waveform._refresh_scale()
        self.waveform.update()
        self.sync_viewport()

    def show_first_second(self):
        lo,hi=self.waveform.extent
        self.waveform.set_view(time_window=(lo,min(hi,lo+1.)))

    def set_display_preset(self,name):
        if name not in ('field','raw','inspection','qc'):
            raise ValueError('Unknown display preset')
        self._qc_initial_view=name=='qc' and not self.waveform.preview
        controls=[self.normalization,self.display_mode,self.reference_lock]
        for widget in controls:
            widget.blockSignals(True)
        self.normalization.setCurrentIndex(self.normalization.findData('trace' if self._applied_gain_method=='legacy_trace' else 'global'))
        self._detail_display_mode = 'density' if name=='inspection' else 'wtva'
        self._display_mode_manual = bool(self.waveform.preview)
        mode = ('density' if self.all_traces_action.isChecked() and self._all_traces_wide
                and not self._display_mode_manual else self._detail_display_mode)
        self.display_mode.setCurrentIndex(self.display_mode.findData(mode))
        self.reference_lock.setChecked(name in ('field', 'qc'))
        for widget in controls:
            widget.blockSignals(False)
        first = FieldFilter('cosine', COSINE_DEFAULTS) if name in ('inspection', 'qc') else None
        self._configure_filter_recipe(FilterRecipe(first))
        self.apply_display_controls()
        if name=='qc':
            if self.waveform.preview:
                lo,hi=self.waveform.extent
                self.waveform.set_view(time_window=(lo,min(hi,lo+.5)))
            else:
                self._qc_initial_view=True
        self.raw_reference.discard()

    def display_changed(self):
        if not self.waveform.has_timed_samples:
            self.sync_trace_navigator()
        amplitude_available = self.waveform.has_timed_samples
        self.amplitude_slider.setEnabled(amplitude_available)
        self.amplitude_factor.setEnabled(amplitude_available)
        self.amplitude_reset.setEnabled(amplitude_available and self.waveform.display_amplitude_factor != 1.)
        status=self.waveform.display_status
        if hasattr(self, 'filter_controls'):
            self.filter_controls.refresh()
        # Let users explicitly select independent shape comparison before
        # opening it; shared mode must never silently disable their gain recipe.
        if hasattr(self,'amplitude_mode'):
            self.amplitude_mode.setEnabled(self.comparison.enabled or self.waveform.gain_active)
        band='Cosine Bandpass: Off'
        field = self.waveform.field_filter_result
        if field is not None:
            band = field.status['label']
            if field.status['design_errors'] and not field.status['error']:
                band += ' · bazı izlerde uygulanamadı'
        elif status.get('band_enabled'):
            band='Cosine Bandpass '+ '/'.join(f'{v:g}' for v in status['corners_hz'])+' Hz · gri uç bölgelerde edge etkisi'
        scope=status.get('amplitude_scope')
        scale=('İZ P98: genlik kıyaslanmaz' if scope=='per_trace' else
               f'SABİT ref={self.waveform.scale:.4g} decode' if scope=='locked_reference' else
               'REF BEKLİYOR: pozitif P98 yok' if scope=='awaiting_reference' else 'ATIŞ/SAYFA P98: atışlar arası kıyaslanmaz')
        if self.comparison.enabled:
            if self.comparison.amplitude_mode=='shared':
                scale=(f'ORTAK ham P98={self.raw_waveform.native_scale:.4g} decode' if self.raw_waveform.native_scale_usable
                       else 'ORTAK REF BEKLİYOR: pozitif ham P98 yok')
                if self.raw_waveform.reference_locked:scale+=' · SABİT'
            else:
                scale='AYRI P98 · şekil karşılaştırması · görünümler arası genlik kıyaslanmaz'
        dc='DC Removal (Mean): On' if status.get('center_dc') else 'DC Removal (Mean): Off'
        message=f'{band} · {dc} · {scale} · clip ±{self.waveform.clip:g} P98 · yalnız gösterim'
        if self.raw_reference.active:
            message = 'Ham referans · Filter / DC Removal / Gain: Off · 1× · ' + scale
        if self._filter_scope_error:
            message = f'Frekans filtresi bekliyor · {self._filter_scope_error} · {dc} · {scale}'
        elif status.get('error'):
            message='Filtre uygulanmadı: '+status['error']
        if status.get('skipped_samples'):
            message+=f" · Filtre uygulanamayan {status['skipped_samples']} örnek"
        gain_status=self.waveform.gain_status
        if gain_status.get('active'):
            label = GAIN_LABELS[self._applied_gain_method]
            agc = gain_status.get('agc')
            message += f' · Gain: {label}'
            if agc is not None:
                message += f" · {agc['window_ms']:g} ms · en çok {agc['maximum_gain']:g}×"
        if gain_status.get('error'):
            message+=' · Kazanç engellendi: '+gain_status['error']
        if hasattr(self,'gain_controls'):
            self.gain_controls.refresh_status(gain_status)
        self.view_status.setText(message)
        self.view_status.setToolTip(message)
        # Spectrum excludes display gain/clip/reference. Refresh only when
        # its actual raw/display arrays or band evidence change.
        spectrum_key=(id(self.waveform.preview),self.waveform.spectral_settings,tuple(id(a) for a in self.waveform.display_samples),
                      status.get('band_enabled'),tuple(status.get('corners_hz',())),status.get('error'))
        if spectrum_key!=getattr(self,'_spectrum_input_key',None):
            self._spectrum_input_key=spectrum_key
            self.spectrum.refresh()
            if hasattr(self,'region_status'):self._sync_region_controls()
        if self.waveform.preview is not None and not self._closing:
            self._prefetch_timer.start()
        self.command_actions.refresh()

    def choose_files(self, *, parent=None):
        paths, _ = QFileDialog.getOpenFileNames(parent or self, 'SEG-D dosyalarını seçin', '',
                                               'SEG-D (*.segd *.sgd *.seg *.SEGD *.SGD *.SEG);;Tüm dosyalar (*)')
        self.add_paths(paths)

    def choose_folder(self):
        path = QFileDialog.getExistingDirectory(self, 'SEG-D klasörü seçin')
        if path:
            paths = [p for p in Path(path).iterdir() if p.is_file() and p.suffix.casefold() in {'.segd', '.sgd', '.seg'}]
            if not paths:
                QMessageBox.information(self, 'Dosya bulunamadı', 'Bu klasörde .segd, .sgd veya .seg bulunamadı.\nUzantısız kayıtları Dosya ekle ile seçebilirsiniz. Alt klasörler taranmaz.')
            self.add_paths(paths)

    def load_demo(self):
        base = Path(__file__).resolve().parents[3] / 'fixtures'
        path = base / 'synthetic' / 'shot_3_1_be.segd'
        if not path.is_file():
            base = Path(__file__).resolve().parents[1] / 'resources'
            path = base / 'demo.segd'
        try:
            manifest = json.loads((base/'manifest.json').read_text(encoding='utf-8'))
            entry = next(f for f in manifest['fixtures'] if f['fixture_id'] == 'SYN-31-BE')
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError('Sentetik dosyanın checksum değeri değişmiş.')
            self._synthetic_paths.add(str(path.resolve()))
            self.add_paths([path])
            for row, item in enumerate(self.entries):
                if isinstance(item, Record) and item.path == str(path.resolve()):
                    self.table.setCurrentCell(row, 0)
                    self.select_row(row)
                    break
        except (OSError, ValueError, StopIteration) as error:
            QMessageBox.warning(self, 'Sentetik örnek açılamadı', str(error))

    def add_paths(self, paths, *, restore_removed=True):
        paths = sorted({str(Path(p).resolve()) for p in paths if Path(p).is_file()}, key=file_order)
        if restore_removed:
            restored = self._removed_shots.keys() & paths
            for path in restored:
                del self._removed_shots[path]
            if restored:
                self.refresh_table()
        new = [p for p in paths if p not in self._known_paths]
        if not new:
            return
        self._known_paths.update(new)
        self._pending_paths.extend(new)
        self.progress.show()
        self.cancel_button.show()
        self.reader_profile.setEnabled(False)
        self._start_next_scan()

    def selected_shots(self):
        rows = [index.row() for index in self.table.selectionModel().selectedRows()]
        return [self.entries[row] for row in rows
                if not self.table.isRowHidden(row) and isinstance(self.entries[row], Record)]

    def update_remove_button(self):
        self.list_remove_button.setEnabled(bool(self.selected_shots()))

    def remove_selected_shots(self):
        shots = self.selected_shots()
        if not shots:
            return
        for shot in shots:
            self._removed_shots.setdefault(shot.path, set()).add(shot.uid)
        self.refresh_table()
        self.statusBar().showMessage(f'{len(shots)} atış listeden ve Günlük QC hesabından çıkarıldı.')

    def set_reader_profile(self, identifier):
        index = self.reader_profile.findData(identifier)
        if index < 0:
            # Preserve explicit expert/CLI pins without exposing them in the normal import flow.
            label = dict((key, text) for text, key in profile_selections()).get(identifier)
            if label is not None:
                self.reader_profile.addItem(label, identifier)
                index = self.reader_profile.count() - 1
        if index < 0:
            raise ValueError('Unknown reader profile')
        self.reader_profile.setCurrentIndex(index)

    def _start_next_scan(self):
        if self._scan_tokens or not self._pending_paths or self._closing:
            return
        path = self._pending_paths.pop(0)
        cancel = Event()
        self.statusBar().showMessage(f'Taranıyor: {Path(path).name} · Bekleyen: {len(self._pending_paths)}')
        self._token += 1
        token = self._token
        self._scan_tokens[token] = path
        if self.sensor_qc is not None and self.sensor_qc.daily_window is not None:
            self.sensor_qc.daily_window.inputs_changed()
        profile = self.reader_profile.currentData()
        allow_rev1_duration = profile == 'rev1-duration-8058'
        self._submit(token, lambda: inspect_file(path, cancel, reader_profile='auto' if allow_rev1_duration else profile,
                                                 allow_rev1_duration=allow_rev1_duration), self._scan_result, cancel)

    def _submit(self, token, function, receiver, cancel, *, background=False):
        worker = Worker(token, function)
        worker.signals.result.connect(receiver)
        worker.signals.finished.connect(self._finished)
        self._workers[token] = worker
        self._cancels[token] = cancel
        if background:
            self._background_tokens.add(token)
        self.pool.start(worker, -1 if background else 0)

    def _finished(self, token):
        self._workers.pop(token, None)
        self._cancels.pop(token, None)
        self._background_tokens.discard(token)
        if token in self._scan_tokens:
            self._scan_tokens.pop(token)
            if self._pending_paths:
                self._start_next_scan()
            else:
                self._refresh_timer.stop()
                self.refresh_table()
                self.reader_profile.setEnabled(True)
                self.progress.hide()
                self.cancel_button.hide()
                self.statusBar().showMessage('Tarama tamamlandı · Destek dışı kayıtlar tanı listesinde tutulur')
                if self.waveform.preview is not None:
                    self._prefetch_timer.start()
        if not self._workers and not self._closing and self.waveform.preview is not None:
            self._prefetch_timer.start()

    def _scan_result(self, payload):
        if self._closing:
            return
        token, result, error = payload
        if error:
            path = self._scan_tokens[token]
            result = Inspection(path, errors=[dict(code='ScanError', offset=0, message=error)])
            self._known_paths.discard(path)
        self.inspections[result.path] = result
        # Incomplete scans are retryable, without duplicating their already indexed records.
        if result.cancelled:
            self._known_paths.discard(result.path)
        if not self.entries and result.records:
            self.refresh_table()
        elif not self._refresh_timer.isActive():
            self._refresh_timer.start()

    def cancel_scan(self):
        for path in self._pending_paths:
            self._known_paths.discard(path)
            self.inspections.setdefault(path, Inspection(path)).cancelled = True
        self._pending_paths.clear()
        for token in self._scan_tokens:
            self._cancels[token].set()
        self.statusBar().showMessage('İptal istendi; güvenle okunan kayıtlar korunuyor.')

    def reload_sources(self):
        if self._scan_tokens or self._pending_paths:
            self.statusBar().showMessage('Yenilemek için süren taramanın bitmesini veya iptalini bekleyin.')
            return
        paths = list(self.inspections)
        self.cancel_prefetch()
        self._preview_cache.clear()
        self._preview_cache_bytes = 0
        self._known_paths.difference_update(paths)
        self.add_paths(paths, restore_removed=False)

    def refresh_table(self):
        if self._closing:
            return
        previous_row = self.table.currentRow()
        previous = self.entries[previous_row] if 0 <= previous_row < len(self.entries) else None
        selected_uids = {shot.uid for shot in self.selected_shots()}
        entries = []
        for path, inspection in sorted(self.inspections.items(), key=lambda item: file_order(item[0])):
            removed = self._removed_shots.get(path, ())
            entries.extend(record for record in inspection.records if record.uid not in removed)
            entries.extend(dict(error, path=path) for error in inspection.errors)
            if inspection.cancelled:
                entries.append(dict(path=path, code='Cancelled', offset=0, message='Tarama iptal edildi; sonraki kayıtlar incelenmedi. Dosyayı tekrar ekleyebilirsiniz.'))
        self.entries = entries
        selected_row = -1
        with QSignalBlocker(self.table):
            self.table.clearSelection()
            self.table.setRowCount(len(entries))
            for row, entry in enumerate(entries):
                if isinstance(entry, Record):
                    text = [f'{Path(entry.path).name}  / {entry.ordinal}', str(entry.ffid), str(len(entry.traces)), 'Deneysel']
                    tooltip = f'{entry.path}\nByte {entry.offset}…{entry.end}\nRev {entry.revision} / {entry.format_code}\nSaha doğrulaması yok'
                    if isinstance(previous, Record) and entry.uid == previous.uid:
                        selected_row = row
                else:
                    text = [Path(entry['path']).name, '—', '—', 'İncelenemedi' if entry['code'] != 'Cancelled' else 'İptal']
                    tooltip = f"{entry['path']}\n{entry['code']} @ {entry['offset']}\n{entry['message']}"
                    if isinstance(previous, dict) and entry == previous:
                        selected_row = row
                for column, value in enumerate(text):
                    item = QTableWidgetItem(value)
                    item.setToolTip(tooltip)
                    self.table.setItem(row, column, item)
            self.apply_row_filter()
            visible_rows = [row for row in range(len(entries)) if not self.table.isRowHidden(row)]
            kept_current = selected_row in visible_rows
            if not kept_current:
                selected_row = next((row for row in visible_rows if row >= previous_row),
                                    visible_rows[-1] if visible_rows else -1)
            selection = QItemSelectionModel.SelectionFlag
            self.table.setCurrentCell(selected_row, 0 if selected_row >= 0 else -1,
                                      selection.NoUpdate if kept_current else selection.ClearAndSelect | selection.Rows)
            for row in visible_rows:
                entry = entries[row]
                if isinstance(entry, Record) and entry.uid in selected_uids:
                    self.table.selectionModel().select(self.table.model().index(row, 0), selection.Select | selection.Rows)
        current = entries[selected_row] if selected_row >= 0 else None
        if current is not previous:
            self.select_row(selected_row)
        self.update_remove_button()
        self._sync_shot_play_button()
        count = sum(isinstance(e, Record) for e in entries)
        self.summary.setText(f'{count} güvenle indekslenen kayıt · {len(entries)-count} tanı · Doğal dosya sırası')
        report_lines = []
        for path, result in self.inspections.items():
            report_lines.append(f'{path}\n  Güvenle indekslenen: {len(result.records)} · İptal: {result.cancelled}')
            report_lines.extend(f"  {e['code']} @ byte {e['offset']}: {e['message']}" for e in result.errors)
        self.diagnostics.setPlainText('\n\n'.join(report_lines))
        if self.sensor_qc is not None and self.sensor_qc.daily_window is not None:
            self.sensor_qc.daily_window.inputs_changed()

    def apply_row_filter(self):
        query = self.search.text().casefold().strip()
        for row in range(self.table.rowCount()):
            text = ' '.join(self.table.item(row, column).text() for column in range(4)).casefold()
            self.table.setRowHidden(row, bool(query and query not in text))

    def filter_rows(self):
        self.apply_row_filter()
        row = self.table.currentRow()
        if row < 0 or self.table.isRowHidden(row):
            self.table.setCurrentCell(-1, -1)
            self.move_record(1, start=-1)
        self.update_remove_button()
        self._sync_shot_play_button()

    def _visible_record_row(self, delta, start=None, *, shots_only=False):
        row = self.table.currentRow() if start is None else start
        while 0 <= row + delta < len(self.entries):
            row += delta
            if not self.table.isRowHidden(row) and (not shots_only or isinstance(self.entries[row], Record)):
                return row
        return None

    def move_record(self, delta, start=None, *, shots_only=False):
        row = self._visible_record_row(delta, start, shots_only=shots_only)
        if row is None:
            return False
        self.table.setCurrentCell(row, 0)
        return True

    def select_row(self, row, column=0, old_row=-1, old_column=-1):
        self._sync_shot_play_button()
        self._trace_pan_window = None
        self.area_selection.cancel(show=True)
        if self.fk_window is not None:
            self.fk_window.set_source(None)
        self._preview_token = -1
        self._prefetch_timer.stop()
        if old_row >= 0 and row >= 0 and row != old_row:
            self._navigation_direction = 1 if row > old_row else -1
        self.linear_noise_controls.set_source(None)
        for token, cancel in self._cancels.items():
            if token not in self._scan_tokens and token not in self._background_tokens:
                cancel.set()
        self.selected = None
        self.sync_trace_page_controls()
        self.hex.clear()
        self._receiver_lines = None
        self._line_time_window = None
        self._record_lines = ()
        self._line_page_starts = ()
        self.trace_scroll.setEnabled(False)
        self._record_traces = self._scope_traces = []
        self._scope_intervals = ()
        self._scope_line_starts = ()
        self._filter_scope_error = None
        for spin in (self.line_start, self.line_count):
            with QSignalBlocker(spin):
                spin.setRange(1, 1)
                spin.setEnabled(False)
        self.line_info.setText('Alıcı hattı bilgisi için kayıt seçin.')
        self.all_lines_button.setEnabled(False)
        if not 0 <= row < len(self.entries):
            self._stop_shot_playback()
            self.cancel_prefetch()
            if self.sensor_qc is not None:
                self.sensor_qc.set_record(None)
            self.heading.setText('Atış kaydını seçin')
            self.sample_info.setText('Seçim yok.')
            self.waveform.set_message('Liste filtresini değiştirin veya bir kayıt seçin.')
            self.info.clear()
            return
        entry = self.entries[row]
        if not isinstance(entry, Record):
            self._stop_shot_playback()
            self.cancel_prefetch()
            if self.sensor_qc is not None:
                self.sensor_qc.set_record(None)
            self.heading.setText(f"{Path(entry['path']).name} · İncelenemeyen bölüm")
            self.waveform.set_message(f"{entry['code']}\n{entry['message']}")
            self.sample_info.setText('Bu bölümde sinyal gösterilmedi. Ham dosya korunuyor.')
            self.info.setPlainText(json.dumps(entry, ensure_ascii=False, indent=2))
            self.tabs.setCurrentWidget(self.diagnostics)
            return
        self.selected = entry
        if self.sensor_qc is not None:
            self.sensor_qc.set_record(entry)
        notice = (f'Rev {entry.revision} · Format {entry.format_code} · Deneysel ham örnek önizlemesi '
                  '· Kalibrasyon ve üretici/saha doğrulaması yok')
        vendor_profile = entry.metadata.get('sercel_profile')
        writer = entry.metadata.get('sercel_writer_model')
        vendor = ' · '.join(part for part in (writer, vendor_profile) if part)
        if vendor:
            notice = f'Rev {entry.revision} · Format {entry.format_code} · Sercel {vendor} · Kalibre edilmemiş'
        if entry.metadata.get('acquisition_context') == 'marine_navigation_tokens':
            notice = 'Süre profili · Rev 1.0 · Deniz kaydına işaret eden başlık · Görüntüleme denemesi; kara stack kabulü değildir'
        if entry.path in self._synthetic_paths:
            notice = 'SENTETİK ÖRNEK · Bilinen test sinyalleri · Gerçek saha verisi değildir'
        self.notice.setText(notice)
        self.notice.setToolTip(notice)
        self.heading.setText(f'FFID {entry.ffid}  ·  Kayıt {entry.ordinal}  ·  {Path(entry.path).name}')
        self.sample_info.setText('Önizleme okunuyor…')
        self.sync_trace_page_controls(label='İz sayfası okunuyor…')
        self.waveform.set_message('Önizleme okunuyor…')
        dt = sorted({round(t.dt*1000, 9) for t in entry.traces})
        first_sample_time = entry.traces[0].t0 if entry.traces and entry.traces[0].timing_known else 'bilinmiyor'
        seismic_type = 0x10 if entry.revision.startswith('3.') else 1
        seismic_count = sum(t.channel_type == seismic_type for t in entry.traces)
        edited_count = sum(t.edit_code == 3 for t in entry.traces)
        storage = entry.metadata.get('storage_unit_label')
        format_details = f'Sercel başlığı: {vendor}\n' if vendor else ''
        if storage:
            format_details += f'Depolama etiketi: SD{storage["revision"]} · {storage["structure"]}\n'
        self.info.setPlainText(f'Dosya: {entry.path}\nKayıt UID (yerel): {entry.uid}\nFFID: {entry.ffid} (küresel event kimliği değildir)\n'
            f'Revizyon: {entry.revision} · Format: {entry.format_code}\nByte aralığı: [{entry.offset}, {entry.end})\n'
            f'{format_details}'
            f'İz sayısı: {len(entry.traces)} · Sismik: {seismic_count} · Sismik dışı: {len(entry.traces) - seismic_count}\n'
            f'Düzenleme işaretli iz (kod 3): {edited_count}\nÖrnek aralıkları (ms): {dt}\n'
            f'Okuyucu profili: {entry.metadata["profile"]}\nÖrnek sayısı kuralı: {entry.metadata["sample_count_rule"]}\n'
            f'İlk izin başlangıç zamanı (s): {first_sample_time}\n'
            'Genlik: decode edilmiş; fiziksel birim bilinmiyor\nKalibrasyon / recorder scaling: uygulanmadı\n'
            'Korelasyon / geometri / saat standardı: bilinmiyor\n\n'+'\n'.join(entry.warnings))
        self._record_traces = self._scope_traces = eligible_traces(entry)
        self._record_lines = tuple(sorted({trace.receiver_line for trace in self._record_traces
                                           if trace.receiver_line is not None}))
        self._restore_line_selection()
        self.update_line_info()
        self.configure_trace_scope()
        self.sync_trace_navigator()
        start = 0 if self.all_traces_action.isChecked() else min(self._page_start, max(0, len(self._scope_traces) - 1))
        self._page_history=[]
        self.request_record_preview(entry, start)

    def remember_preview_page(self, key, page_result):
        samples = page_result[2]
        size = samples * 8
        if key not in self._preview_cache and size <= _PREVIEW_CACHE_BYTES:
            while (self._preview_cache_bytes + size > _PREVIEW_CACHE_BYTES
                   or len(self._preview_cache) >= _PREVIEW_CACHE_PAGES):
                _, oldest = self._preview_cache.popitem(last=False)
                self._preview_cache_bytes -= oldest[2] * 8
            self._preview_cache[key] = page_result
            self._preview_cache_bytes += size

    def _preview_result(self, payload):
        token, result, error = payload
        if self._closing or token != self._preview_token:
            return
        trace_pan_window, self._trace_pan_window = self._trace_pan_window, None
        if error:
            self.waveform.set_message(error)
            self.sync_trace_page_controls(label='İz sayfası açılamadı')
            self.sample_info.setText('Önizleme açılamadı; tanı kaydı aşağıda.')
            self.diagnostics.appendPlainText(error)
            self._stop_shot_playback('Atış önizlemesi açılamadı · Otomatik ilerleme durdu.')
            return
        page_result, active, raw, gain, frame = result
        preview, text, samples, invalid, zero_traces = page_result
        self.remember_preview_page(self._preview_key, page_result)
        self.waveform.remember_frame(preview, frame)
        if self._fullscreen_on_load and any(trace.timing_known and samples.size
                                            for trace, samples in zip(preview.traces, preview.samples)):
            self._fullscreen_on_load = False
            if self._context_open and self._context_key == 'veri':
                self.close_context()
            self.focus_button.setChecked(True)
        self.waveform.reference_context=(self.reader_profile.currentData(),self.selected.revision,self.selected.format_code,str(Path(self.selected.path).parent))
        self.comparison.set_preview(preview, active=active, raw=raw, gain=gain)
        if not preview.samples and self._selected_line_ids is not None:
            names = ', '.join(f'{line:.12g}' for line in self._selected_line_ids)
            self.waveform.message = f'Seçili hat {names} bu FFID’de bulunmuyor. Görünüm bölümünden hat seçin veya Tüm hatlar komutunu kullanın.'
            self.waveform.update()
        if self.fk_window is not None:
            self.fk_window.set_source(preview)
        self.linear_noise_controls.set_source(preview)
        all_traces = self.all_traces_action.isChecked()
        if trace_pan_window is not None and preview.samples:
            left, right = trace_pan_window
            self.waveform.set_view(trace_window=(max(0., left - preview.trace_start),
                                                 min(float(len(preview.samples)), right - preview.trace_start)))
            self._reset_page_horizontal = False
        elif all_traces:
            self.waveform.reset_view()
            self._reset_page_horizontal = self._qc_initial_view = False
        elif self._reset_page_horizontal and preview.samples:
            self._reset_page_horizontal = False
            self.waveform.set_view(trace_window=(0., float(len(preview.samples))))
        if self._qc_initial_view and self.waveform.has_timed_samples:
            self._qc_initial_view=False
            lo,hi=self.waveform.extent
            self.waveform.set_view(time_window=(lo,min(hi,lo+.5)))
        if self._line_time_window is not None and self.waveform.has_timed_samples:
            self.waveform.set_view(time_window=self._line_time_window)
        self._line_time_window = None
        if not all_traces:
            self._page_start=preview.trace_start
        self.hex.setPlainText(text)
        seismic_type = 0x10 if self.selected.revision.startswith('3.') else 1
        auxiliary = bool(preview.traces and preview.traces[0].channel_type != seismic_type)
        if preview.samples:
            trace_group = 'Sismik dışı iz' if auxiliary else 'Sismik iz'
            page = f'{trace_group} {preview.trace_start + 1}–{preview.trace_start + len(preview.samples)} / {preview.total_traces}'
            if zero_traces:
                page += f' · {zero_traces} iz tümüyle sıfır'
            if preview.receiver_lines is not None:
                names = ', '.join(f'{line:.12g}' for line in preview.receiver_lines)
                page += f' · Hat {names}' if len(preview.receiver_lines) <= 3 else f' · {len(preview.receiver_lines)} alıcı hattı'
            elif len(self._record_lines) > 1:
                page += f' · {len(self._record_lines)} alıcı hattı'
            if all_traces:
                page += ' · Tüm izler'
            elif self._all_traces_on_load and not self._all_traces_available:
                page += ' · Sayfalı görünüm'
        else:
            page = 'Örnek içeren iz yok'
        if self._selected_line_ids is not None:
            missing = set(self._selected_line_ids) - set(self._receiver_lines or ())
            if missing:
                page += f' · {len(missing)} seçili hat bu atışta yok'
        self.sync_trace_page_controls(preview, page)
        note = ''
        untimed = sum(not trace.timing_known for trace in preview.traces)
        if untimed:
            note += f' · Başlangıç zamanı bilinmeyen {untimed} iz çizilmedi'
        coverage = f' · {_TRUNCATED_PREVIEW} ile sınırlı' if preview.truncated_samples else ''
        self.sample_info.setText(f'{page} · {samples:,} örnek'
            f'{coverage}{note} · Kalibre edilmemiş genlik · NaN/Inf: {invalid}')
        self.sync_viewport()
        self.tabs.setCurrentWidget(self.info)
        self._prefetch_timer.start()
        self._schedule_shot_advance()

    def export_report(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Yerel tanı raporu kaydet', 'segd_tani_raporu.json', 'JSON (*.json)')
        if path:
            try:
                self.write_report(path)
                self.statusBar().showMessage(f'Yerel tanı raporu kaydedildi: {path}')
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, 'Kaydedilemedi', str(error))

    def write_report(self, path):
        target = Path(path).resolve()
        if target.suffix.casefold() != '.json' or str(target).casefold() in {p.casefold() for p in self._known_paths | set(self.inspections)}:
            raise ValueError('Tanı raporu ayrı bir .json dosyası olmalı; kaynak SEG-D üzerine yazılamaz.')
        viewport = self.comparison.active_waveform.viewport_report()
        report = {'application_version': __version__, 'algorithm_version': READER_ALGORITHM_VERSION,
                  'display': dict(self.waveform.display_status,processing_applied=False,
                                  filter_recipe=asdict(self.filter_controls.applied),
                                  time_window_seconds=viewport['time_window_seconds'],viewport=viewport,
                                  all_traces_overview=self.all_traces_action.isChecked() and self.waveform.preview is not None,
                                  spectrum_trace_position=self.spectrum.trace.value(),spectrum=self.spectrum.report(),comparison=self.comparison.report(),
                                  context_ui=dict(layout_version='shot-floating-1',section=self._context_key,
                                      tool_window_open=self._context_open,details_window_open=self.details_window.isVisible(),
                                      fullscreen=self.isFullScreen(),
                                      agc_engine_available=True,stack_engine_available=False)),
                  'format_capabilities': capabilities(),
                  'samples_included': False, 'inspections': [r.report() for r in self.inspections.values()]}
        report['release_scope'] = 'v1_readonly_qc_viewer'
        report['display']['raw_reference_active'] = self.raw_reference.active
        if self.selected is not None:
            preview = self.waveform.preview
            report['display']['processing_scope'] = dict(
                record_uid=self.selected.uid,
                receiver_lines=list(self._record_lines if self._receiver_lines is None else self._receiver_lines),
                all_receiver_lines=self._receiver_lines is None,
                trace_count=len(self._scope_traces),
                loaded_trace_count=len(preview.samples) if preview else 0,
                timed_loaded_trace_count=sum(trace.timing_known for trace in preview.traces) if preview else 0,
                indexed_sample_intervals_seconds=self._scope_intervals,
                execution='loaded_native_trace_samples_on_each_page',
                spectral_filter_block_reason=self._filter_scope_error)
        report['display']['area_selection'] = dict(algorithm_version='shot-shared-area-2',
            record_uid=self.waveform.preview.record_uid if self.waveform.preview else None,
            region=asdict(self.waveform.region) if self.waveform.region is not None else None,
            coordinate_frame='loaded_preview_seconds_and_zero_based_trace_ordinals',
            processing_mask=False, preferred_receiver_lines=self._selected_line_ids,
            actual_receiver_lines=self._receiver_lines,
            missing_receiver_lines=tuple(line for line in self._selected_line_ids or ()
                                         if line not in (self._receiver_lines or ())))
        report['available_features'] = dict(stack=False, geometry_import=False, raw_editing=False,
                                          image_export=True, display_filters=True, gain=True,
                                          region_spectrum=True,
                                          linear_noise_diagnostics='cizgisel' in self.context_menu_actions,
                                          trace_header_inspection=True, sensor_threshold_qc=True)
        if self.sensor_qc is not None and self.sensor_qc.record is self.selected and self.selected is not None:
            report['sensor_qc'] = self.sensor_qc.report()
        if self.fk_window is not None and self.fk_window.result is not None:
            report['fk_filter_preview'] = self.fk_window.result.metadata
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    def show_about(self):
        QMessageBox.about(self, 'SEG-D Imager hakkında',
            f'<b>SEG-D Imager v{__version__}</b><br>Windows x64 · QC Viewer<br><br>'
            'Salt okunur atış inceleme, görüntüleme filtreleri, Gain, bölgesel spektrum '
            've işlem notlu PNG kaydı.<br><br>'
            'Okuyucu desteği doğrulanmış dar profillerle sınırlıdır; tüm SEG-D varyantları için garanti verilmez. '
            'Genlik kalibrasyonu ve Stack bu sürümde yoktur.<br><br>'
            'Taşınabilir dağıtımda EXE ile _internal klasörünü birlikte tutun. '
            'Kullanım ve üçüncü taraf lisansları paket klasöründedir.')

    def dragEnterEvent(self, event):
        accept_file_drop(event)

    def dropEvent(self, event):
        if accept_file_drop(event):
            self.add_dropped_paths(event.mimeData().urls())

    def add_dropped_paths(self, urls):
        paths = []
        for url in urls:
            if not url.isLocalFile():
                continue
            filename = url.toLocalFile()
            if not filename:
                continue
            path = Path(filename)
            if path.is_file():
                paths.append(path)
            elif path.is_dir():
                try:
                    paths.extend(p for p in path.iterdir() if p.is_file() and p.suffix.casefold() in {'.segd', '.sgd', '.seg'})
                except OSError as error:
                    self.statusBar().showMessage(f'{path.name} açılamadı. {error}')
        self.add_paths(paths)

    def closeEvent(self, event):
        self._closing = True
        self._stop_shot_playback()
        self.area_selection.cancel(show=False)
        self.cancel_prefetch()
        self.image_export.shutdown()
        self.spectrum.cancel_analysis()
        self.linear_noise_controls.cancel_analysis()
        self.linear_noise_controls.view.close()
        if self.fk_window is not None:
            self.fk_window.close()
        if self.sensor_qc is not None:
            self.sensor_qc.close()
            if self.sensor_qc.daily_window is not None:
                self.sensor_qc.daily_window.close()
        self.close_context()
        self.details_button.setChecked(False)
        self._refresh_timer.stop()
        self._viewport_timer.stop()
        self._viewport_requests.clear()
        self._pending_paths.clear()
        for cancel in self._cancels.values():
            cancel.set()
        # Workers use only bounded local reads; keep QObject owners alive until done.
        self.pool.waitForDone()
        event.accept()


def main(argv=None):
    parser = argparse.ArgumentParser(description=f'SEG-D Imager v{__version__} · Salt okunur QC Viewer')
    parser.add_argument('--version', action='version', version=__version__)
    parser.add_argument('--validate-installation', metavar='REPORT', help=argparse.SUPPRESS)
    parser.add_argument('files', nargs='*', help='Salt okunur açılacak SEG-D dosyaları')
    parser.add_argument('--reader-profile', choices=[identifier for _, identifier in profile_selections()], default='auto')
    parser.add_argument('--display-preset',choices=['field','raw','inspection','qc'],default='field')
    parser.add_argument('--window-mode',choices=['normal','maximized','fullscreen'],
                        help='Başlangıç pencere düzeni; varsayılan ilk başarılı yüklemede tam ekrandır')
    args = parser.parse_args(argv)
    if args.validate_installation:
        from segd_imager.release_validation import validate_installation
        return validate_installation(args)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    configure_app(app)
    window = MainWindow(fullscreen_on_load=args.window_mode is None)
    window.set_reader_profile(args.reader_profile)
    window.set_display_preset(args.display_preset)
    if args.window_mode=='normal':
        window.show()
    else:
        window.showMaximized()
        if args.window_mode=='fullscreen':
            window.focus_button.setChecked(True)
    if args.files:
        paths = []
        for value in args.files:
            path = Path(value)
            if path.is_dir():
                paths.extend(p for p in path.iterdir() if p.is_file() and p.suffix.casefold() in {'.sgd','.segd','.seg'})
            else:
                paths.append(path)
        QTimer.singleShot(0, lambda: window.add_paths(paths))
    return app.exec()
