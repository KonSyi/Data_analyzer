"""Общие исключения."""

from __future__ import annotations


class Cancelled(Exception):
    """Работа прервана пользователем."""


def check_stop(stop) -> None:
    """Бросает Cancelled, если пользователь нажал «Остановить»."""
    if stop is not None and stop():
        raise Cancelled()
