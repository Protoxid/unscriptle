"""One-time interactive PKCE OAuth 2.0 helper for Fanvue.

Loads FANVUE_CLIENT_ID and FANVUE_CLIENT_SECRET from the persona's sealed .env,
opens the Fanvue authorization URL, captures the callback code (or accepts a
pasted callback URL), exchanges it, and stores the sealed FANVUE_REFRESH_TOKEN.

Usage:
  python scripts/fanvue_auth.py --persona NAME
"""
from __future__ import annotations

import http.server
import pathlib
import secrets
import sys
import urllib.parse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def main() -> int:
    from agent import places
    places.choose()

    from agent.config import config
    from agent.fanvue_client import FanvueClient, build_authorize_url, generate_pkce
    from studio.store import Store

    store = Store.here()
    env = store.env()
    client_id = (env.get("FANVUE_CLIENT_ID") or config.fanvue_client_id).strip()
    client_secret = (env.get("FANVUE_CLIENT_SECRET") or config.fanvue_client_secret).strip()
    redirect_uri = (env.get("FANVUE_REDIRECT_URI") or config.fanvue_redirect_uri).strip()
    if not (client_id and client_secret):
        print("Set FANVUE_CLIENT_ID and FANVUE_CLIENT_SECRET in the persona's .env (or Studio) first.")
        return 1

    verifier, challenge = generate_pkce()
    state = secrets.token_urlsafe(16)
    auth_url = build_authorize_url(client_id, redirect_uri, challenge, state)
    print("\nOpen this URL in your browser and authorize your Fanvue app:\n")
    print(auth_url)
    print()

    parsed = urllib.parse.urlparse(redirect_uri)
    code = ""
    got_state = ""

    if parsed.hostname in ("127.0.0.1", "localhost") and parsed.port:
        captured: dict[str, str] = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                captured["code"] = (qs.get("code") or [""])[0]
                captured["state"] = (qs.get("state") or [""])[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"Fanvue authorization received. You can close this tab.")

            def log_message(self, format, *args):
                return

        try:
            with http.server.HTTPServer((parsed.hostname, parsed.port), Handler) as srv:
                srv.timeout = 180
                print(f"Waiting up to 180s for callback on {redirect_uri} ...")
                srv.handle_request()
            code = captured.get("code", "")
            got_state = captured.get("state", "")
        except OSError:
            code = ""

    if not code:
        pasted = input("Paste the full callback URL (or authorization code): ").strip()
        if "code=" in pasted:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(pasted).query)
            code = (qs.get("code") or [""])[0]
            got_state = (qs.get("state") or [""])[0]
        else:
            code = pasted
            got_state = state

    if not code or (got_state and got_state != state):
        print("Authorization failed: missing code or state mismatch.")
        return 1

    client = FanvueClient(client_id=client_id, client_secret=client_secret, refresh_token="")
    client.exchange_code(code, verifier, redirect_uri=redirect_uri, env_path=store.env_file)
    print("Success! Sealed FANVUE_REFRESH_TOKEN saved to the persona's .env (token not displayed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
