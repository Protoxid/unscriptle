"""Start Unscriptle Studio, the local page for making a persona. It is only reachable from this computer.

  python studio.py                 opens the page in your browser
  python studio.py --no-browser    only prints the address
  python studio.py --persona NAME  opens that one at once
"""
import argparse
import contextlib
import os
import sys
import webbrowser

os.environ.setdefault("PERSONA_MODE", "offline")  # Studio never goes live and never loads the keys into its own process
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        with contextlib.suppress(Exception):
            _stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--persona", default="", metavar="NAME")
    args = parser.parse_args()
    from agent import places
    from studio import server
    from studio.characters import Characters
    from studio.store import Store
    try:
        http = server.make(Characters(Store.here(), places.folder_name(args.persona)), args.port)
    except OSError:
        print("Studio is open already. Use the window that is open, or press Ctrl+C in it to close it, then start Studio again.\n"
              f"No other Studio window? Then another program uses port {args.port}. Try: python studio.py --port {args.port + 1}")
        return 1
    address = f"http://localhost:{http.server_address[1]}/?open={http.token}"
    print(f"Unscriptle Studio is open at {address}\n"
          "Leave this window open while a character runs. Ctrl+C here stops everyone started from Studio, then closes it.", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    with contextlib.suppress(KeyboardInterrupt):
        http.serve_forever()
    try:
        if http.running.names():
            print(f"Stopping {', '.join(http.running.names())} and saving. This can take a minute, longer while a photo is being made.", flush=True)
        http.running.stop_all()
        http.chats.end()
    except KeyboardInterrupt:
        print("They finish and save on their own.")
    print("Closed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
