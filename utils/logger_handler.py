import atexit
import logging
import logging.handlers
import os
import queue
import sys
from api.context import request_id_var
from utils.db_log_handler import DatabaseLogHandler


# 日志格式配置
DEFAULT_LOG_FORMAT = logging.Formatter(
    "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"
)

_log_listener = None
_db_handler = None


def _parse_log_level(env_name: str, default: int) -> int:
    raw = os.getenv(env_name, "").strip().upper()
    if not raw:
        return default
    return getattr(logging, raw, default)


class NonBlockingQueueHandler(logging.handlers.QueueHandler):
    """有界非阻塞日志队列处理器：队列满时丢弃并节流告警，绝不阻塞业务线程。"""

    def __init__(self, log_queue: queue.Queue):
        super().__init__(log_queue)
        self.dropped_count = 0

    def enqueue(self, record: logging.LogRecord):
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            self.dropped_count += 1
            if self.dropped_count == 1 or self.dropped_count % 100 == 0:
                print(
                    f"[logger_handler] 日志队列已满，累计丢弃 {self.dropped_count} 条日志",
                    file=sys.stderr,
                )


# 修改 Python 的日志 LogRecord 创建工厂，让它每次创建日志记录时，自动从请求上下文中取出 request_id 并附加进去
def _install_request_id_record_factory():
    """
        给每条 LogRecord 注入 request_id
        这样在任何地方写 logger.info()
        最终进入数据库时都能带上当前请求的 request_id
    """
    # 取出原始工厂
    old_factory = logging.getLogRecordFactory()

    # 避免重复包装
    if getattr(old_factory, "_smart_sweep_wrapped_", False):
        return

    def record_factory(*args, **kwargs):
        # 原始工厂创建标准LogRecord
        record = old_factory(*args, **kwargs)

        try:
            # 注入 request_id
            record.request_id = request_id_var.get(None)
        except Exception:
            record.request_id = None

        return record

    # 设置标记
    record_factory._smart_sweep_wrapped_ = True
    # 用 setLogRecordFactory 把新工厂安装到 logging 模块里. 从此以后，系统中任何 logger.info() 产生的日志记录都会自动包含 request_id 属性.
    logging.setLogRecordFactory(record_factory)


def shutdown_logging():
    """优雅停止后台日志消费线程并刷空数据库日志缓冲区（幂等）。"""
    global _log_listener, _db_handler

    listener = _log_listener
    _log_listener = None
    if listener is not None:
        try:
            listener.stop()
        except Exception as exc:
            print(f"[logger_handler] stop listener failed: {exc}", file=sys.stderr)

    handler = _db_handler
    _db_handler = None
    if handler is not None:
        try:
            handler.close()
        except Exception as exc:
            print(f"[logger_handler] close db handler failed: {exc}", file=sys.stderr)


def _build_async_queue_handler(
        console_level: int,
        db_level: int,
) -> logging.Handler:
    """
        构造有界异步日志队列
        业务线程：
            logger.info()
                ↓
            NonBlockingQueueHandler.put_nowait 入队，立即返回
        后台线程：
            QueueListener 消费队列
                ↓
            控制台输出 + MySQL 批量写入
    """
    global _log_listener, _db_handler
    queue_maxsize = max(1, int(os.getenv("LOG_QUEUE_MAXSIZE", "10000")))
    log_queue = queue.Queue(maxsize=queue_maxsize)

    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)

    handlers: list[logging.Handler] = [console_handler]
    log_to_db = os.getenv("LOG_TO_DB", "true").strip().lower() not in ("0", "false", "no")
    if log_to_db:
        # 创建批量数据库处理器
        db_handler = DatabaseLogHandler(level=db_level)
        db_handler.setFormatter(DEFAULT_LOG_FORMAT)
        _db_handler = db_handler
        handlers.append(db_handler)
    else:
        _db_handler = None

    # 启动后台监听线程(消费者)
    _log_listener = logging.handlers.QueueListener(
        log_queue,
        *handlers,
        respect_handler_level=True,     # 每个handler只处理符合自己级别的日志
    )
    _log_listener.start()       # 启动后台线程(全局唯一)

    atexit.register(shutdown_logging)     # 注册优雅关闭

    # 创建有界非阻塞 QueueHandler(生产者)
    queue_handler = NonBlockingQueueHandler(log_queue)
    queue_handler.setLevel(min(console_level, db_level))

    return queue_handler


def get_logger(
        name: str = "agent",
        console_level: int | None = None,
        file_level: int | None = None,
        log_file=None,
) -> logging.Logger:
    _install_request_id_record_factory()

    resolved_console = (
        console_level
        if console_level is not None
        else _parse_log_level("LOG_CONSOLE_LEVEL", logging.INFO)
    )
    resolved_db = (
        file_level
        if file_level is not None
        else _parse_log_level("LOG_DB_LEVEL", logging.INFO)
    )

    logger = logging.getLogger(name)
    logger.setLevel(min(resolved_console, resolved_db))

    if logger.handlers:
        return logger

    logger.propagate = False

    queue_handler = _build_async_queue_handler(
        console_level=resolved_console,
        db_level=resolved_db,
    )
    logger.addHandler(queue_handler)

    return logger


# 快捷获取日志器
logger = get_logger()


if __name__ == '__main__':
    logger.info("信息日志")
    logger.error("错误日志")
    logger.warning("警告日志")
    logger.debug("调试日志")
    shutdown_logging()