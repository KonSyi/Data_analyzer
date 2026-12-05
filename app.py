"""Запуск приложения PMViewer.

    python app.py

Важно: тяжёлые импорты (PySide6 и GUI) спрятаны внутрь ``main()``. Дочерние
процессы параллельного расчёта (multiprocessing, режим spawn) импортируют этот
файл как ``__main__`` — так они не тянут за собой Qt и стартуют заметно быстрее.
"""

from __future__ import annotations

import sys


def main() -> int:
    from PySide6.QtWidgets import QApplication

    from pmview import config
    from pmview.gui import theme
    from pmview.gui.mainwindow import MainWindow

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    app = QApplication(sys.argv)
    app.setApplicationName(config.APP_NAME)
    app.setApplicationVersion(config.APP_VERSION)
    app.setOrganizationName("PMViewer")
    theme.apply_plot_font(app)
    settings = config.load_settings()
    theme.apply_theme(app, settings.get("theme") == "dark")
    window = MainWindow(settings)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
