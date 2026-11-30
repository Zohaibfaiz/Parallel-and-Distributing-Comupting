"""Local network helpers: find this PC's IPv4 addresses and broadcast targets.

A direct Ethernet cable between two PCs usually gives both of them an
"automatic private" address (169.254.x.x, a.k.a. APIPA / link-local).  That is
why LANShare can work with *zero IP configuration*: discovery packets are
broadcast on every interface, including link-local ones.
"""
from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass

try:  # psutil gives exact netmasks; everything still works without it
    import psutil  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    psutil = None


@dataclass(frozen=True)
class Interface:
    name: str
    ip: str
    netmask: str

    @property
    def broadcast(self) -> str:
        try:
            net = ipaddress.IPv4Network(f"{self.ip}/{self.netmask}", strict=False)
            return str(net.broadcast_address)
        except ValueError:
            return "255.255.255.255"

    @property
    def is_link_local(self) -> bool:
        return self.ip.startswith("169.254.")


def hostname() -> str:
    try:
        return socket.gethostname() or "This PC"
    except OSError:
        return "This PC"


def local_interfaces() -> list[Interface]:
    """All non-loopback IPv4 interfaces that are up."""
    found: list[Interface] = []
    if psutil is not None:
        try:
            stats = psutil.net_if_stats()
            for name, addrs in psutil.net_if_addrs().items():
                if name in stats and not stats[name].isup:
                    continue
                for a in addrs:
                    if a.family == socket.AF_INET and a.address and not a.address.startswith("127."):
                        found.append(Interface(name, a.address, a.netmask or "255.255.255.0"))
        except Exception:
            found = []
    if not found:  # fallback without psutil
        ips: set[str] = set()
        try:
            ips.update(socket.gethostbyname_ex(socket.gethostname())[2])
        except OSError:
            pass
        try:  # the "which address would I use to reach the LAN" trick
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("10.255.255.255", 1))
            ips.add(s.getsockname()[0])
            s.close()
        except OSError:
            pass
        for ip in sorted(ips):
            if not ip.startswith("127."):
                mask = "255.255.0.0" if ip.startswith("169.254.") else "255.255.255.0"
                found.append(Interface("lan", ip, mask))
    return found


def local_ips() -> list[str]:
    return [i.ip for i in local_interfaces()]


def is_this_pc(ip: str) -> bool:
    return ip.startswith("127.") or ip in local_ips()


def describe_link() -> str:
    """Human readable one-liner for the status bar."""
    ifaces = local_interfaces()
    if not ifaces:
        return "No network connection - plug in the LAN cable"
    parts = []
    for i in ifaces:
        tag = " (auto IP)" if i.is_link_local else ""
        parts.append(f"{i.ip}{tag}")
    return "This PC: " + "  |  ".join(parts)
