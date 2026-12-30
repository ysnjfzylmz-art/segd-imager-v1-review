"""Windowed executable entry: local rotating error log, no working-directory dependency."""
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys


def run():
    # Windowed PyInstaller has no standard streams. Some numerical dependencies
    # still expect file-like objects; never create these inside the application folder.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, 'w', encoding='utf-8')
    if sys.stderr is None:
        sys.stderr = open(os.devnull, 'w', encoding='utf-8')
    folder = Path(os.environ.get('LOCALAPPDATA', Path.home()/'AppData/Local'))/'SEG-D Imager'/'logs'
    log_path = folder/'application.log'
    logger = logging.getLogger('segd_imager')
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(log_path, maxBytes=524288, backupCount=2, encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.ERROR)
    except OSError:
        logger.addHandler(logging.NullHandler())

    def error_hook(kind, error, tb):
        logger.error('Unhandled exception', exc_info=(kind, error, tb))
        # An acceptance process must fail with an exit code rather than wait
        # behind a modal startup error. Normal interactive runs show the cause.
        if '--validate-installation' in sys.argv:
            return
        message = f'İşlem tamamlanamadı: {kind.__name__}\n{error}\n\nYerel hata kaydı: {log_path}'
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox
            if QApplication.instance():
                QMessageBox.critical(None, 'SEG-D Imager · Hata', message)
                return
        except ImportError:
            pass
        if sys.platform == 'win32':
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, 'SEG-D Imager · Açılış hatası', 0x10)

    sys.excepthook = error_hook
    try:
        from segd_imager.ui.app import main
        return main()
    except Exception:
        error_hook(*sys.exc_info())
        return 1


if __name__ == '__main__':
    raise SystemExit(run())
