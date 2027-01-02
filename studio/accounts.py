"""Free, read-only questions to the services, asked only when the button is pressed. An answer never holds a key."""
import json
import urllib.error
import urllib.parse
import urllib.request

from agent import local_llm
from agent.config import AgentConfig

from .store import Refused

TELEGRAM = "https://api.telegram.org/bot"


def ask(url, body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "User-Agent": "PersonaBase/1.0", **(headers or {})})
    with urllib.request.urlopen(request, timeout=15) as answer:
        return json.loads(answer.read(1_000_000))


def _try(question, works, refused) -> dict:
    try:
        return {"ok": True, "says": works(question())}
    except Refused as error:
        return {"ok": False, "says": str(error)}
    except urllib.error.HTTPError as error:
        return {"ok": False, "says": refused if error.code in (400, 401, 403, 404) else f"The service answered with error {error.code}. Try again later."}
    except Exception:  # its text could hold the address with the key in it
        return {"ok": False, "says": "Could not be reached. Is this computer online?"}


def _telegram(env) -> dict:
    """The bot, after a look whether the saved ID is someone who has written to it."""
    bot = ask(f"{TELEGRAM}{env['TELEGRAM_BOT_TOKEN']}/getMe")
    if env.get("TELEGRAM_CHAT_ID"):
        try:
            ask(f"{TELEGRAM}{env['TELEGRAM_BOT_TOKEN']}/getChat?{urllib.parse.urlencode({'chat_id': env['TELEGRAM_CHAT_ID']})}")
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
            raise Refused("The bot works, but nobody with your saved Telegram ID has written to it. The ID is not your phone number: "
                          "under Private chat, press Find my ID.") from None
    return bot


def _local(env) -> dict:
    """Whether the local models that are set are there, see pictures, and are loaded with room for the long prompts."""
    found = local_llm.look(local_llm.address(env.get("LOCAL_LLM_URL")))
    if not found:
        return {"ok": False, "says": "Nothing answers at its address. Start the program and its server first."}
    says, ok = [], True
    for name in local_llm.used(env):
        model = local_llm.called(found["models"], name) or (found["models"][0] if found["app"] == "llama.cpp" else None)
        if not model:
            ok = False
            says.append(f"There is no model called {name} there.")
            continue
        small = model["context"] and model["context"] < local_llm.ENOUGH
        ok = ok and not small
        says.append(f"{name} is there" + (f", but holds only {model['context']:,} tokens. Load it with a context of {local_llm.ENOUGH:,} or more." if small else "."))
        sees_for = (env.get("VISION_MODEL") or local_llm.LOCAL + (env.get("LOCAL_LLM_MODEL") or "")) == local_llm.LOCAL + name
        if sees_for and model["sees"] is False:
            says.append("It cannot see pictures: photos you send are not understood, and photos for Bluesky are not posted. Another model under Image checks & vision solves that.")
    return {"ok": ok, "says": " ".join(says)}


def find_local(also) -> list:
    """The local servers that answer now, with their models."""
    return [{**found, "models": [{**m, "small": bool(m["context"] and m["context"] < local_llm.ENOUGH)} for m in found["models"]]} for found in local_llm.find(also)]


def check(store, typed=None) -> dict:
    """{account: {ok, says}} for the accounts of a persona; ok is None for one it does not use. A key typed but not saved yet goes before the saved one."""
    env, settings = {**store.env(), **store.typed_keys(typed or {})}, AgentConfig()
    handle = (env.get("BSKY_HANDLE") or store.state()["persona"]["handle"] or "").strip()
    bsky_base = (env.get("BSKY_XRPC_BASE") or settings.bsky_xrpc_base).rstrip("/")
    openrouter_base = (env.get("OPENROUTER_BASE_URL") or settings.openrouter_base_url).rstrip("/")
    questions = {
        "bluesky": (handle and env.get("BSKY_APP_PASSWORD"),
                    lambda: ask(f"{bsky_base}/com.atproto.server.createSession", {"identifier": handle, "password": env["BSKY_APP_PASSWORD"]}),
                    lambda _: f"Signed in as {handle}.", "Bluesky did not accept this handle and app password."),
        "openrouter": (env.get("OPENROUTER_API_KEY"),
                       lambda: ask(f"{openrouter_base}/key", headers={"Authorization": f"Bearer {env['OPENROUTER_API_KEY']}"}),
                       lambda _: "The key works.", "OpenRouter did not accept this key."),
        "telegram": (env.get("TELEGRAM_BOT_TOKEN"), lambda: _telegram(env),
                     lambda answer: f"The bot is @{answer['result']['username']}.", "Telegram did not accept this token."),
    }
    found = {name: _try(question, works, refused) if there else {"ok": False, "says": "Not filled in yet."}
             for name, (there, question, works, refused) in questions.items()}
    if not env.get("OPENROUTER_API_KEY") and not local_llm.needs_openrouter(env):
        found["openrouter"] = {"ok": None, "says": "Not needed: every step runs on your local model."}
    if local_llm.used(env):
        found["local"] = _local(env)
    if not handle and not env.get("BSKY_APP_PASSWORD"):
        found["bluesky"] = {"ok": None, "says": "Optional, and not used. The persona only talks with you on Telegram."}
    elif not env.get("BSKY_APP_PASSWORD"):
        found["bluesky"]["says"] = "The app password is missing. Without a Bluesky account, clear the handle under Identity."
    elif not handle:
        found["bluesky"]["says"] = "The handle is missing: fill it in under Identity."
    return found


def telegram_people(store) -> list:
    """Who has written to the bot privately, to find your own ID. Only looks: the messages stay unread for the persona."""
    token = store.env().get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise Refused("Save the bot token first.")
    try:
        rows = ask(f"{TELEGRAM}{token}/getUpdates")["result"]
    except urllib.error.HTTPError as error:
        raise Refused("The persona is running and reads this bot already." if error.code == 409 else "Telegram did not accept this token.") from None
    except Exception:
        raise Refused("Telegram could not be reached.") from None
    chats = [(row.get("message") or {}).get("chat") or {} for row in rows if isinstance(row, dict)]
    return [{"id": i, "name": n} for i, n in {str(c["id"]): str(c.get("first_name") or "")[:60] for c in chats if c.get("type") == "private"}.items()]
