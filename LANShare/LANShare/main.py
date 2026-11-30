"""LANShare launcher.

    python main.py                 -> GUI (Sender / Receiver / History)
    python main.py --receiver      -> GUI, opens on the Receiver page
    python main.py --cli ...       -> command-line mode (see lanshare/cli.py)
"""
import sys


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        from lanshare.cli import main as cli_main
        return cli_main(sys.argv[2:])
    try:
        from lanshare.gui.main_window import run_gui
    except ImportError as exc:  # PySide6 missing
        print("PySide6 is not installed.\nRun:  pip install -r requirements.txt\n\n", exc)
        return 1
    return run_gui(sys.argv)


if __name__ == "__main__":
    sys.exit(main())
