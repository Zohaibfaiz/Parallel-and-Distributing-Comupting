"""Wire protocol: length-prefixed JSON messages + raw file streams.

Every control message is:   MAGIC(4) | length(uint32, big endian) | JSON(utf-8)

Transfer conversation (TCP):

  sender    -> receiver : {"type": "manifest", ...}     what is about to be sent
  receiver  -> sender   : {"type": "accept"} | {"type": "reject", "reason": ...}
  sender    -> receiver : for every file in the manifest:
                              <size bytes of raw data><32 byte SHA-256 digest>
  receiver  -> sender   : {"type": "done", "ok": bool, ...}
"""
from __future__ import annotations

import json
import socket
import struct

from .config import MAGIC, MAX_HEADER_BYTES

_HEADER = struct.Struct("!4sI")


class ProtocolError(Exception):
    """The other side sent something we do not understand / must not accept."""


class TransferError(Exception):
    """A transfer failed (message is safe to show to the user)."""


class TransferCancelled(Exception):
    """The user cancelled the transfer."""


def send_msg(sock: socket.socket, obj: dict) -> None:
    data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    sock.sendall(_HEADER.pack(MAGIC, len(data)) + data)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            raise ConnectionError("Connection closed by the other PC")
        buf += chunk
    return bytes(buf)


def recv_msg(sock: socket.socket) -> dict:
    magic, length = _HEADER.unpack(recv_exact(sock, _HEADER.size))
    if magic != MAGIC:
        raise ProtocolError("Not a LANShare connection")
    if length > MAX_HEADER_BYTES:
        raise ProtocolError("Message too large")
    try:
        msg = json.loads(recv_exact(sock, length).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError("Corrupted message") from exc
    if not isinstance(msg, dict):
        raise ProtocolError("Malformed message")
    return msg
