import json
import logging
import os
import sys
import threading
import time
from datetime import datetime, timedelta

from session.models import AppLogORM
from utils.db import SessionLocal

_PRUNE_INTERVAL_SECONDS = 6 * 3600  # 每 6 小时触发一次过期日志清理


def prune_old_logs(retention_days: int = 30) -> int:
    """清理超过保留天数的历史运行日志，避免 app_logs 表无限膨胀。"""
    if retention_days <= 0:
        return 0

    cutoff = datetime.now() - timedelta(days=retention_days)
    db = SessionLocal()
    try:
        deleted = (
            db.query(AppLogORM)
            .filter(AppLogORM.created_at < cutoff)
            .delete(synchronize_session=False)
        )
        db.commit()
        return int(deleted or 0)
    except Exception as exc:
        db.rollback()
        print(
            f"[DatabaseLogHandler] prune old logs failed: {type(exc).__name__}:{exc}",
            file=sys.stderr,
        )
        return 0
    finally:
        db.close()


class DatabaseLogHandler(logging.Handler):
    """
        将 python logging 记录批量写入数据库（MySQL / SQLite）
        注意：
            1. 不能使用业务请求中的 db session
            2. 使用独立的 _buffer_lock 交换批次，绝不在定时刷新线程中持有 logging.Handler.lock
            3. 写入失败不能再 logger.error，否则会递归打印日志
    """
    def __init__(
            self,
            level=logging.INFO,
            batch_size: int | None = None,
            flush_interval: float | None = None,
            retention_days: int | None = None,
    ):
        super().__init__(level=level)
        self.batch_size = max(
            1,
            batch_size if batch_size is not None else int(os.getenv("LOG_BATCH_SIZE", "50")),
        )
        self.flush_interval = (
            flush_interval
            if flush_interval is not None
            else float(os.getenv("LOG_FLUSH_INTERVAL", "2.0"))
        )
        self.retention_days = (
            retention_days
            if retention_days is not None
            else int(os.getenv("LOG_RETENTION_DAYS", "30"))
        )

        self._buffer: list[dict] = []
        self._buffer_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._last_prune_at = time.monotonic()
        self._flusher: threading.Thread | None = None

        if self.flush_interval > 0 and self.batch_size > 1:
            self._flusher = threading.Thread(
                target=self._flush_loop,
                name="db-log-flusher",
                daemon=True,
            )
            self._flusher.start()

    def _record_to_payload(self, record: logging.LogRecord) -> dict:
        exception_text = None
        if record.exc_info:
            exception_text = self.formatException(record.exc_info)
        elif getattr(record, "exc_text", None):
            exception_text = record.exc_text

        metadata = {"created_by": "logging"}
        return {
            "created_at": datetime.fromtimestamp(record.created),
            "logger_name": record.name,
            "level": record.levelname,
            "level_no": record.levelno,
            "message": record.getMessage(),
            "pathname": record.pathname,
            "filename": record.filename,
            "module": record.module,
            "func_name": record.funcName,
            "lineno": record.lineno,
            "process_id": record.process,
            "thread_id": str(record.thread),
            "request_id": getattr(record, "request_id", None),
            "exception_text": exception_text,
            "stack_text": getattr(record, "stack_info", None),
            "source": "runtime",
            "metadata_json": json.dumps(metadata, ensure_ascii=False),
        }

    def _flush_loop(self):
        while not self._stop_event.wait(self.flush_interval):
            self.flush()

    def emit(self, record: logging.LogRecord):
        try:
            payload = self._record_to_payload(record)
        except Exception as exc:
            print(
                f"[DatabaseLogHandler] format log failed: {type(exc).__name__}:{exc}",
                file=sys.stderr,
            )
            return

        batch_to_write: list[dict] | None = None
        with self._buffer_lock:
            self._buffer.append(payload)
            if len(self._buffer) >= self.batch_size or record.levelno >= logging.ERROR:
                batch_to_write = self._buffer
                self._buffer = []

        if batch_to_write:
            self._write_batch(batch_to_write)

    def _write_batch(self, batch: list[dict]):
        if not batch:
            return

        db = SessionLocal()
        committed = False
        try:
            db.add_all([AppLogORM(**item) for item in batch])
            db.commit()
            committed = True
        except Exception as exc:
            db.rollback()
            # 不要在这 logger.error，否则日志会无限递归
            print(
                f"[DatabaseLogHandler] write batch ({len(batch)}) failed: {type(exc).__name__}:{exc}",
                file=sys.stderr,
            )
        finally:
            db.close()

        if committed and self.retention_days > 0:
            now_mono = time.monotonic()
            if now_mono - self._last_prune_at >= _PRUNE_INTERVAL_SECONDS:
                self._last_prune_at = now_mono
                prune_old_logs(self.retention_days)

    def flush(self):
        with self._buffer_lock:
            if not self._buffer:
                return
            batch_to_write = self._buffer
            self._buffer = []

        self._write_batch(batch_to_write)

    def close(self):
        self._stop_event.set()
        if self._flusher and self._flusher.is_alive() and self._flusher is not threading.current_thread():
            self._flusher.join(timeout=2.0)
        self.flush()
        super().close()
