import logging
import socket
import sys

import pytest

from climateclaw.core.logging_setup import (
    LengthPrefixedSysLogHandler,
    _syslog_socket_type,
)


def test_syslog_socket_type_maps_tcp_and_udp():
    assert _syslog_socket_type("tcp") == socket.SOCK_STREAM
    assert _syslog_socket_type("udp") == socket.SOCK_DGRAM


def test_syslog_socket_type_rejects_invalid_protocol():
    assert _syslog_socket_type("tpc") is None


def _record(msg: str, level: int = logging.INFO) -> logging.LogRecord:
    return logging.makeLogRecord(
        {"msg": msg, "levelno": level, "levelname": logging.getLevelName(level)}
    )


def _read_frames(conn: socket.socket, count: int) -> list[bytes]:
    """Read `count` length-prefixed records ("<length> <record>") from the connection."""
    buf = b""
    frames: list[bytes] = []
    while len(frames) < count:
        if b" " in buf:
            length_str, rest = buf.split(b" ", 1)
            length = int(length_str)
            if len(rest) >= length:
                frames.append(rest[:length])
                buf = rest[length:]
                continue
        chunk = conn.recv(65536)
        assert chunk, "connection closed before all frames arrived"
        buf += chunk
    assert buf == b"", f"unexpected trailing bytes: {buf!r}"
    return frames


@pytest.fixture
def tcp_handler():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen()
    server.settimeout(2)
    handler = LengthPrefixedSysLogHandler(
        address=server.getsockname(),
        facility=LengthPrefixedSysLogHandler.LOG_LOCAL0,
        socktype=socket.SOCK_STREAM,
    )
    handler.ident = "svc-1: "
    handler.handleError = lambda record: pytest.fail("handleError called")
    conn, _ = server.accept()
    conn.settimeout(2)
    yield handler, conn
    conn.close()
    handler.close()
    server.close()


def test_tcp_records_are_length_prefixed_without_nul(tcp_handler):
    handler, conn = tcp_handler
    handler.emit(_record("first line\nsecond line"))
    handler.emit(_record("warned", logging.WARNING))

    # local0 = 16; info = 6, warning = 4.
    assert _read_frames(conn, 2) == [
        b"<134>svc-1: first line\nsecond line",
        b"<132>svc-1: warned",
    ]


def test_frame_length_counts_bytes_not_characters(tcp_handler):
    handler, conn = tcp_handler
    handler.emit(_record("temperature in °C"))

    assert _read_frames(conn, 1) == ["<134>svc-1: temperature in °C".encode()]


def test_traceback_stays_in_one_frame(tcp_handler):
    handler, conn = tcp_handler
    try:
        1 / 0
    except ZeroDivisionError:
        record = logging.makeLogRecord(
            {
                "msg": "boom",
                "levelno": logging.ERROR,
                "levelname": "ERROR",
                "exc_info": sys.exc_info(),
            }
        )
    handler.emit(record)

    [frame] = _read_frames(conn, 1)
    assert frame.startswith(b"<131>svc-1: boom\nTraceback")
    assert frame.endswith(b"ZeroDivisionError: division by zero")


def test_udp_records_have_no_nul_or_length_prefix():
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.bind(("127.0.0.1", 0))
    receiver.settimeout(2)
    handler = LengthPrefixedSysLogHandler(
        address=receiver.getsockname(),
        facility=LengthPrefixedSysLogHandler.LOG_LOCAL0,
        socktype=socket.SOCK_DGRAM,
    )
    handler.ident = "svc-1: "
    try:
        handler.emit(_record("hello"))
        assert receiver.recv(65536) == b"<134>svc-1: hello"
    finally:
        handler.close()
        receiver.close()
