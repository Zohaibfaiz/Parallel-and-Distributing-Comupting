"""End-to-end tests of the transfer engine over loopback.

Run:  python -m unittest discover -s tests -v
"""
import hashlib
import os
import socket
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lanshare.protocol import TransferCancelled, TransferError, send_msg, recv_msg  # noqa: E402
from lanshare.transfer import (ReceiverServer, dedupe_toplevel, scan_path,  # noqa: E402
                               send_transfer, text_item, SendItem)
from lanshare.utils import safe_parts  # noqa: E402


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = os.path.join(self.tmp.name, "src")
        self.dst = os.path.join(self.tmp.name, "dst")
        os.makedirs(self.src)
        self.port = free_port()
        self.events, self.texts, self.results = [], [], []
        self.server = ReceiverServer(lambda: self.dst, host="127.0.0.1", port=self.port,
                                     on_event=self.events.append,
                                     on_text=lambda t, p: self.texts.append(t),
                                     on_complete=self.results.append)
        self.server.start()

    def tearDown(self):
        self.server.stop()
        self.tmp.cleanup()

    def send(self, paths, **kw):
        groups = [scan_path(p)[0] for p in paths]
        return send_transfer("127.0.0.1", self.port, dedupe_toplevel(groups), **kw)

    def make_file(self, rel, size):
        p = os.path.join(self.src, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(os.urandom(size))
        return p


class TransferTests(Base):
    def test_single_file(self):
        f = self.make_file("a.bin", 3_500_000)
        res = self.send([f])
        self.assertTrue(res.ok)
        self.assertEqual(sha(f), sha(os.path.join(self.dst, "a.bin")))

    def test_empty_file_and_empty_dir(self):
        self.make_file("proj/empty.txt", 0)
        os.makedirs(os.path.join(self.src, "proj", "blank"))
        self.assertTrue(self.send([os.path.join(self.src, "proj")]).ok)
        self.assertTrue(os.path.isdir(os.path.join(self.dst, "proj", "blank")))
        self.assertEqual(os.path.getsize(os.path.join(self.dst, "proj", "empty.txt")), 0)

    def test_folder_tree_preserved(self):
        files = {"p/a.txt": 10, "p/sub/b.bin": 2_000_000, "p/sub/deep/c.bin": 1234}
        for rel, n in files.items():
            self.make_file(rel, n)
        res = self.send([os.path.join(self.src, "p")])
        self.assertTrue(res.ok)
        self.assertEqual(res.files, 3)
        for rel in files:
            self.assertEqual(sha(os.path.join(self.src, rel)), sha(os.path.join(self.dst, rel)))

    def test_multi_file_selection_and_name_clash(self):
        a = self.make_file("x/same.txt", 100)
        b = self.make_file("y/same.txt", 200)
        self.assertTrue(self.send([a, b]).ok)
        names = sorted(os.listdir(self.dst))
        self.assertEqual(len(names), 2)               # both arrived, none overwritten

    def test_existing_file_is_not_overwritten(self):
        f = self.make_file("a.txt", 50)
        self.send([f])
        self.send([f])
        self.assertEqual(sorted(os.listdir(self.dst)), ["a (1).txt", "a.txt"])

    def test_text_message(self):
        res = send_transfer("127.0.0.1", self.port, [text_item("salam LAN \u2713")])
        self.assertTrue(res.ok)
        self.assertEqual(self.texts, ["salam LAN \u2713"])

    def test_zip_bundle_is_extracted(self):
        self.make_file("pack/one.bin", 700_000)
        self.make_file("pack/inner/two.txt", 99)
        res = self.send([os.path.join(self.src, "pack")], compress=True)
        self.assertTrue(res.ok)
        self.assertEqual(sha(os.path.join(self.src, "pack/one.bin")),
                         sha(os.path.join(self.dst, "pack/one.bin")))
        self.assertTrue(os.path.exists(os.path.join(self.dst, "pack/inner/two.txt")))
        self.assertFalse([n for n in os.listdir(self.dst) if n.endswith(".zip")])

    def test_progress_reports_speed(self):
        f = self.make_file("big.bin", 20_000_000)
        seen = []
        self.send([f], on_progress=seen.append)
        self.assertTrue(any(p.phase == "transferring" and p.speed > 0 for p in seen))
        self.assertEqual(seen[-1].phase, "done")
        self.assertEqual(seen[-1].done_bytes, 20_000_000)

    def test_cancel_leaves_no_partial_files(self):
        f = self.make_file("huge.bin", 60_000_000)
        cancel = threading.Event()

        def watcher(p):
            if p.done_bytes > 5_000_000:
                cancel.set()

        with self.assertRaises(TransferCancelled):
            self.send([f], cancel=cancel, on_progress=watcher)
        import time
        time.sleep(0.5)
        leftovers = os.listdir(self.dst) if os.path.exists(self.dst) else []
        self.assertEqual(leftovers, [])


class SafetyAndErrors(Base):
    def test_path_traversal_blocked(self):
        with self.assertRaises(Exception):
            safe_parts("../../evil.txt")
        s = socket.create_connection(("127.0.0.1", self.port))
        send_msg(s, {"type": "manifest", "items": [
            {"kind": "file", "path": "../../evil.txt", "size": 3}]})
        reply = recv_msg(s)
        s.close()
        self.assertEqual(reply["type"], "reject")
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "evil.txt")))

    def test_corrupted_data_is_detected(self):
        s = socket.create_connection(("127.0.0.1", self.port))
        send_msg(s, {"type": "manifest", "sender": "t", "items": [
            {"kind": "file", "path": "bad.bin", "size": 4}]})
        self.assertEqual(recv_msg(s)["type"], "accept")
        s.sendall(b"abcd" + b"\x00" * 32)                  # wrong digest
        done = recv_msg(s)
        s.close()
        self.assertFalse(done["ok"])
        self.assertEqual(done["failed"], ["bad.bin"])
        self.assertFalse(os.path.exists(os.path.join(self.dst, "bad.bin")))

    def test_receiver_not_running(self):
        f = self.make_file("a.txt", 5)
        items, _ = scan_path(f)
        with self.assertRaises(TransferError) as cm:
            send_transfer("127.0.0.1", free_port(), items)
        self.assertIn("Receiver", str(cm.exception))

    def test_missing_file_reported(self):
        item = SendItem("file", "ghost.txt", 5, os.path.join(self.src, "ghost.txt"))
        with self.assertRaises(TransferError):
            send_transfer("127.0.0.1", self.port, [item])

    def test_garbage_connection_ignored(self):
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall(b"GET / HTTP/1.1\r\n\r\n")
        s.close()
        f = self.make_file("ok.txt", 5)
        self.assertTrue(self.send([f]).ok)                 # server still healthy

    def test_declined_by_receiver(self):
        self.server.auto_accept = False
        self.server.on_incoming = lambda info: False
        f = self.make_file("a.txt", 5)
        with self.assertRaises(TransferError) as cm:
            self.send([f])
        self.assertIn("declined", str(cm.exception).lower())


if __name__ == "__main__":
    unittest.main()
