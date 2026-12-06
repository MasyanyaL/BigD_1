from __future__ import annotations

import re

_CREDENTIALS = re.compile(r"(://)[^@/\s]+@")


def mask_source(value) -> str:
    """rtsp://user:password@host/x -> rtsp://***@host/x (пароли не попадают в логи, события и API)."""
    return _CREDENTIALS.sub(r"\1***@", str(value))