"""Auto-discovery of connected PCs using UDP broadcast beacons.

* A running **Receiver** announces itself every ~1.5 s on every interface.
* A **Sender** listens for those beacons and shows the PCs it hears.

Because the beacons are broadcast on each network interface (including the
169.254.x.x addresses Windows assigns on a bare Ethernet cable), nobody has to
type or configure an IP address.
"""
from __future__ import annotations

import json
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field

from .config import (APP_NAME, BEACON_INTERVAL, DISCOVERY_PORT, PEER_EXPIRY,
                     PROTOCOL_VERSION, TRANSFER_PORT)
from .netutil import is_this_pc, local_interfaces


@dataclass
class Peer:
    id: str
    name: str
    ip: str
    port: int
    last_seen: float = field(default_factory=time.monotonic)

    @property
    def is_local(self) -> bool:
        return is_this_pc(self.ip)

    @property
    def label(self) -> str:
        where = " (this PC)" if self.is_local else ""
        return f"{self.name}{where}  -  {self.ip}"


class Discovery:
    def __init__(self, device_name: str, transfer_port: int = TRANSFER_PORT,
                 discovery_port: int = DISCOVERY_PORT):
        self.device_name = device_name
        self.transfer_port = transfer_port
        self.discovery_port = discovery_port
        self.instance_id = uuid.uuid4().hex
        self.listen_error: str | None = None
        self._peers: dict[str, Peer] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._listening = False
        self._announcing = False

    # ------------------------------------------------------------- control
    def start_listening(self) -> None:
        if self._listening:
            return
        self._listening = True
        self._stop.clear()
        t = threading.Thread(target=self._listen_loop, name="lanshare-discover", daemon=True)
        t.start()
        self._threads.append(t)

    def start_announcing(self) -> None:
        if self._announcing:
            return
        self._announcing = True
        self._stop.clear()
        t = threading.Thread(target=self._announce_loop, name="lanshare-announce", daemon=True)
        t.start()
        self._threads.append(t)

    def stop_announcing(self) -> None:
        self._announcing = False

    def stop(self) -> None:
        self._stop.set()
        self._listening = False
        self._announcing = False
        for t in self._threads:
            t.join(timeout=2)
        self._threads.clear()

    def peers(self) -> list[Peer]:
        now = time.monotonic()
        with self._lock:
            for pid in [k for k, p in self._peers.items() if now - p.last_seen > PEER_EXPIRY]:
                del self._peers[pid]
            return sorted(self._peers.values(), key=lambda p: (p.is_local, p.name.lower()))

    # ----------------------------------------------------------- announcer
    def _beacon(self) -> bytes:
        return json.dumps({
            "app": APP_NAME, "v": PROTOCOL_VERSION, "id": self.instance_id,
            "name": self.device_name, "port": self.transfer_port,
        }).encode("utf-8")

    def _announce_loop(self) -> None:
        while not self._stop.is_set() and self._announcing:
            data = self._beacon()
            targets: list[tuple[str, str]] = [("", "127.0.0.1")]  # same-PC demo
            for iface in local_interfaces():
                targets.append((iface.ip, iface.broadcast))
                targets.append((iface.ip, "255.255.255.255"))
            for src_ip, dst in targets:
                try:
                    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
                    if src_ip:
                        s.bind((src_ip, 0))      # force this interface (the cable)
                    s.sendto(data, (dst, self.discovery_port))
                except OSError:
                    pass
                finally:
                    try:
                        s.close()
                    except Exception:
                        pass
            self._stop.wait(BEACON_INTERVAL)

    # ------------------------------------------------------------ listener
    def _listen_loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            sock.bind(("", self.discovery_port))
        except OSError as exc:
            self.listen_error = f"Auto-discovery unavailable: {exc}"
            sock.close()
            return
        sock.settimeout(0.5)
        while not self._stop.is_set() and self._listening:
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            self._handle(data, addr[0])
        sock.close()

    def _handle(self, data: bytes, ip: str) -> None:
        try:
            msg = json.loads(data.decode("utf-8"))
            if msg.get("app") != APP_NAME:
                return
            pid, name, port = str(msg["id"]), str(msg["name"]), int(msg["port"])
        except (ValueError, KeyError, TypeError, UnicodeDecodeError):
            return
        now = time.monotonic()
        with self._lock:
            known = self._peers.get(pid)
            # prefer a real LAN address over 127.0.0.1 when we hear both
            if known and ip.startswith("127.") and not known.ip.startswith("127."):
                known.last_seen = now
                return
            self._peers[pid] = Peer(pid, name, ip, port, now)
