"""Progress reporting utilities for long-running CLI operations."""

import sys
import threading
import time


# ── ANSI Color Codes ───────────────────────────────────────────────────────
C_RESET = "\033[0m"
C_GRAY = "\033[90m"
C_RED = "\033[31m"
C_GREEN = "\033[32m"
C_YELLOW = "\033[33m"
C_CYAN = "\033[36m"
C_BOLD = "\033[1m"

_SPINNER_CHARS = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


class ProgressReporter:
    """Report progress for long-running operations in the CLI.

    Supports both counted progress (3/5 images) and indeterminate spinners.
    """

    def __init__(self) -> None:
        self._task_name: str = ""
        self._total_steps: int | None = None
        self._current_step: int = 0
        self._spinner_thread: threading.Thread | None = None
        self._spinning: bool = False

    def start(self, task_name: str, total_steps: int | None = None) -> None:
        """Begin a new task. Shows a spinner for indeterminate or step counter for counted tasks."""
        self._task_name = task_name
        self._total_steps = total_steps
        self._current_step = 0
        if total_steps is None:
            self._start_spinner(task_name)
        else:
            print(f"  {C_YELLOW}{task_name}...{C_RESET}", flush=True)

    def update(self, step: int, message: str) -> None:
        """Update progress. For counted tasks shows [step/total] message."""
        self._current_step = step
        self._stop_spinner()
        if self._total_steps:
            print(f"    [{step}/{self._total_steps}] {message}", flush=True)
        else:
            print(f"    {C_GRAY}{message}{C_RESET}", flush=True)

    def done(self, message: str) -> None:
        """Mark the task as done."""
        self._stop_spinner()
        print(f"  {C_GREEN}✓ {message}{C_RESET}", flush=True)

    def error(self, message: str) -> None:
        """Mark the task as failed."""
        self._stop_spinner()
        print(f"  {C_RED}✗ {message}{C_RESET}", flush=True)

    def _start_spinner(self, label: str) -> None:
        """Start a background spinner animation."""
        self._spinning = True

        def _spin() -> None:
            idx = 0
            while self._spinning:
                char = _SPINNER_CHARS[idx % len(_SPINNER_CHARS)]
                sys.stderr.write(f"\r  {C_YELLOW}{char} {label}...{C_RESET}  ")
                sys.stderr.flush()
                idx += 1
                time.sleep(0.08)
            # Clear the spinner line
            sys.stderr.write("\r" + " " * 60 + "\r")
            sys.stderr.flush()

        self._spinner_thread = threading.Thread(target=_spin, daemon=True)
        self._spinner_thread.start()

    def _stop_spinner(self) -> None:
        """Stop the background spinner."""
        if self._spinning:
            self._spinning = False
            if self._spinner_thread:
                self._spinner_thread.join(timeout=0.5)
                self._spinner_thread = None
