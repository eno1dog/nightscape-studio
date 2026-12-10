"""Background worker that runs a stacking job without freezing the UI."""

from __future__ import annotations

import threading
import traceback

from PySide6.QtCore import QThread, Signal

from ..pipeline import CancelledError, PipelineError, StackJob, StackResult, run_job


class JobWorker(QThread):
    progress = Signal(float, str)
    preview = Signal(object)     # small uint8 RGB frame while stacking
    log = Signal(str)
    done = Signal(object)        # StackResult
    failed = Signal(str)
    canceled = Signal()

    def __init__(self, job: StackJob, parent=None):
        super().__init__(parent)
        self.job = job
        self._stop = threading.Event()
        self.error_trace = ""

    # ------------------------------------------------------------------ api
    def cancel(self):
        self._stop.set()

    def is_cancelled(self) -> bool:
        return self._stop.is_set()

    # ---------------------------------------------------------------- thread
    def run(self):
        try:
            result: StackResult = run_job(
                self.job,
                progress=lambda frac, msg: self.progress.emit(float(frac), msg),
                log=lambda msg: self.log.emit(msg),
                cancel=self._stop.is_set,
                on_preview=lambda image: self.preview.emit(image),
            )
        except CancelledError:
            self.canceled.emit()
        except PipelineError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # unexpected bug: keep the UI alive
            self.error_trace = traceback.format_exc()
            self.failed.emit(f"{exc.__class__.__name__}: {exc}")
        else:
            self.done.emit(result)


class TaskWorker(QThread):
    """Run an arbitrary callable with progress and cancellation.

    The callable receives this worker so it can call ``report()``, ``note()``
    and ``is_cancelled()``.  Any result object is delivered through ``done``.
    """

    progress = Signal(float, str)
    log = Signal(str)
    done = Signal(object)
    failed = Signal(str)
    canceled = Signal()

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn
        self._stop = threading.Event()
        self.error_trace = ""

    def cancel(self):
        self._stop.set()

    def is_cancelled(self) -> bool:
        return self._stop.is_set()

    def report(self, frac: float, message: str):
        self.progress.emit(float(frac), message)

    def note(self, message: str):
        self.log.emit(message)

    def run(self):
        try:
            result = self._fn(self)
        except (CancelledError, InterruptedError):
            self.canceled.emit()
        except Exception as exc:  # unexpected bug: keep the UI alive
            self.error_trace = traceback.format_exc()
            self.failed.emit(f"{exc.__class__.__name__}: {exc}")
        else:
            self.done.emit(result)
