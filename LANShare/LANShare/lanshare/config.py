"""Global constants for LANShare."""
from pathlib import Path

APP_NAME = "LANShare"
VERSION = "1.0.0"

# --- Networking -------------------------------------------------------------
DISCOVERY_PORT = 50505           # UDP: receivers announce themselves here
TRANSFER_PORT = 50506            # TCP: the actual file data
CHUNK_SIZE = 1024 * 1024         # 1 MiB read/write chunk (good for gigabit LAN)
SOCKET_BUFFER = 4 * 1024 * 1024  # 4 MiB send / receive buffers
CONNECT_TIMEOUT = 8.0            # seconds to wait while connecting
SOCKET_TIMEOUT = 30.0            # seconds of silence before a transfer is aborted
DECISION_TIMEOUT = 120.0         # seconds the sender waits for receiver to accept
BEACON_INTERVAL = 1.5            # seconds between discovery announcements
PEER_EXPIRY = 6.0                # seconds before a silent receiver disappears

# --- Protocol ---------------------------------------------------------------
MAGIC = b"LSHR"
PROTOCOL_VERSION = 1
MAX_HEADER_BYTES = 128 * 1024 * 1024   # a manifest of ~500k files still fits
DIGEST_SIZE = 32                       # SHA-256 digest after every file
PART_SUFFIX = ".lanshare-part"         # temp name while a file is arriving

# --- Local storage ----------------------------------------------------------
DATA_DIR = Path.home() / ".lanshare"
SETTINGS_FILE = DATA_DIR / "settings.json"
HISTORY_FILE = DATA_DIR / "history.json"
DEFAULT_SAVE_DIR = Path.home() / "Downloads" / "LANShare"
HISTORY_LIMIT = 2000
