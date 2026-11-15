"""Console + file training logger and formatting helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Callable, TextIO


class TrainLogger:
    """Print to console and append the same lines to ``output/train.log``."""

    path: Path
    _file: TextIO

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = path.open("w", encoding="utf-8")
        started: str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._file.write(f"# simple-rnn training log\n# started: {started}\n\n")
        self._file.flush()

    def __call__(
        self,
        *args: object,
        end: str = "\n",
        flush: bool = False,
        **kwargs: object,
    ) -> None:
        text: str = " ".join(str(argument) for argument in args)
        kwargs.pop("file", None)
        print(text, end=end, flush=flush, **kwargs)  # type: ignore[arg-type]
        self._file.write(text + end)
        self._file.flush()

    def close(self) -> None:
        finished: str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._file.write(f"\n# finished: {finished}\n")
        self._file.close()


def format_elapsed(seconds: float) -> str:
    """Format seconds as ``H:MM:SS`` or ``M:SS`` for log footers."""
    total: int = max(0, int(seconds))
    hours: int
    rem: int
    hours, rem = divmod(total, 3600)
    minutes: int
    secs: int
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def eta(elapsed: float, step: int, total_steps: int) -> str:
    """Estimate remaining time from average seconds/step so far."""
    if step <= 0 or total_steps <= step:
        return format_elapsed(0.0)
    remaining: float = (elapsed / step) * (total_steps - step)
    return format_elapsed(remaining)


TableRow = tuple[str, str, str]
LogFn = Callable[..., None]


def print_table(
    title: str,
    rows: list[TableRow],
    log: LogFn = print,
) -> None:
    """Print a simple ASCII Setting / Value / Notes table."""
    headers: TableRow = ("Setting", "Value", "Notes")
    widths: list[int] = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))

    def fmt(cols: TableRow) -> str:
        return (
            f"| {cols[0]:<{widths[0]}} "
            f"| {cols[1]:<{widths[1]}} "
            f"| {cols[2]:<{widths[2]}} |"
        )

    rule: str = (
        f"+-{'-' * widths[0]}-"
        f"+-{'-' * widths[1]}-"
        f"+-{'-' * widths[2]}-+"
    )
    log()
    log(title)
    log(rule)
    log(fmt(headers))
    log(rule)
    for row in rows:
        log(fmt(row))
    log(rule)
