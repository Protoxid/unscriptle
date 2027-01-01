# Handoff

State on 1 January 2027 (version 0.4.0). Written for whoever takes Unscriptle over: what it is, what works, what has not been tried, and what to do first.

## In short

Unscriptle is the empty base for an AI persona that lives on its own: it talks with its owner on Telegram, posts on Bluesky or Fanvue, and has a life, feelings and memories it builds itself. **Studio**, a local web page, makes the persona in seven steps. No persona, keys or chats are in this repository.

It has been tested live with a real account. The automatic tests use stand-ins and send nothing.

| | |
| --- | --- |
| Code | [GitHub](https://github.com/Protoxid/unscriptle), branch `main` |
| Language | Python: 3.11 in GitHub's check, 3.13 on Windows. Four libraries, versions pinned in `requirements.txt` |
| Tests | 1,666 in 106 test files, all passing offline via `python scripts/run_tests.py` (Windows and Linux). They run on GitHub for every change |
| Runs on | Windows, Linux or macOS; day and night on a small Linux server |
| Paid services | OpenRouter (thinking and writing; a local model can do it instead), Kie.ai (photos, optional) |
| Free services | Telegram, and Bluesky if wanted |

## Try it in ten minutes

```
pip install -r requirements.txt
python scripts/run_tests.py
python studio.py
```

Studio opens in the browser. Its address changes at every start, so a bookmark will not work. Each character gets a folder of its own, `characters/NAME`, which git ignores. When the last page says "Ready to launch", `python agent_runner.py --status` shows the persona offline, free of charge.

`--daemon` is real: it writes, posts and spends. Read rule 1 in [AGENTS.md](../AGENTS.md) before running anything else.

## Where to look

| You want to | Go to |
| --- | --- |
| Understand it | [README](../README.md), then [How it works](HOW_IT_WORKS.md) |
| Know the private chat | [TELEGRAM.md](TELEGRAM.md) |
| Put it on a server | [deploy/README_VPS.md](../deploy/README_VPS.md) |
| Change the code | [AGENTS.md](../AGENTS.md): the rules, for people and coding agents |
| Change the web page | `studio/page/` (what you see), `studio/store.py` (what it saves), `studio/server.py` |
| Change the test chat | `studio/chat.py` (the stand-in for Telegram, and the test's own memory), `tryOut` in `studio/page/app.js`. A new call to Telegram in `agent/telegram_transport.py` needs its `bot_…` method there |
| Change a decision or a text | `agent/mind.py` decides, `agent/private_writing.py` writes to the owner, `agent/public_writing.py` writes for Bluesky |
| Change what is taken from a character card | `studio/cards.py` reads it, `fromCard` in `studio/page/app.js` shows it |
| Change where a character's files lie | `agent/places.py`; `studio/characters.py` makes and lists them |
| Change how local models are called | `agent/local_llm.py`, and `_query_local` in `agent/llm_transport.py` |
| Change a default | `agent/config.py`; the ones Studio shows are listed in `studio/settings.json` |
| Optional local voice notes | `agent/voice_stt.py` (`VOICE_STT=true`, requires `faster-whisper`) |
| Fanvue | [FANVUE.md](FANVUE.md), `agent/fanvue_client.py`, `agent/fanvue_queue.py`, `agent/fanvue_orders.py`, `scripts/fanvue_auth.py` |
| Local ComfyUI | [COMFYUI.md](COMFYUI.md), `agent/comfy_engine.py` |
| Synthetic evals | `scripts/eval_live.py` and `scripts/eval_fixtures.json` (isolated, budget-capped, zero private data) |

The prompts say "she" for the persona and "he" for the owner. `worded()` in `agent/persona.py` turns that into the right pronouns. It is a convention, not a leftover.

## Hardening and observability added (23 December 2026)

- Role-matched OpenRouter defaults (`ORCHESTRATOR_MODEL`, `OPERATOR_TEXT_MODEL`, `FEELINGS_MODEL`, `PEOPLE_MODEL`, `CLASSIFIER_MODEL`, `VISION_MODEL`, `FALLBACK_TEXT_MODEL`, `POST_TEXT_MODEL`, `PRIMARY_TEXT_MODEL`) exposed in Studio **Settings**.
- Read-only zero-spend `python agent_runner.py --preflight` (shown on Studio **Launch**), prompt caching on the private path, bounded retries on `429`/pre-send failures (fail-closed on `5xx`/timeouts), OpenRouter reservation reconciliation, rolling daily vault snapshots (`data/snapshots/`), and Bluesky JWT session reuse/refresh.
- Expanded `/health` metrics: cached tokens, LLM issue counts (`429`/`5xx`/timeout/retry), image issue counts (refusal/fallback/review rejected), and bounded reply/LLM latency percentiles.
- World-building recall & compaction (`people`, `old_people`, `places`, `old_places`, resolved `ripples` in `memory_index.py` `VERSION = 2`), optional local hybrid semantic recall (`SEMANTIC_MEMORY=true`), Telegram `reply_to_message` context (never passed to order authorization), same-day private selfie continuity, structural cadence habit detection (`habits.py`), and synthetic multi-turn evals (`scripts/eval_live.py`).

## Making a new version

`CHANGELOG.md` is the only place with the version number. While you work, collect what a user will notice under `## Unreleased` at the top, one line each, in plain words: Studio shows them to everybody. When it goes out:

1. Turn that heading into `## 0.5.0 - 2027-01-31`: the next number and the date. The middle number goes up for something new, the last one for repairs only.
2. Run the tests; they check the list. Commit and push to `main`. From then on Studio tells people about it.
3. Tag that commit `v0.5.0` and make a GitHub release with the same lines.

## Decisions to keep

- **Openly an AI, always an adult.** Enforced in code and listed in the README under "What is fixed". Public Bluesky stays non-sexual; optional Fanvue creator mode allows adult/boudoir creator themes under `allow_adult=True` while enforcing adult-only and all privacy checks.
- **Nothing is scripted.** No preset hobbies, routines, moods, text lengths or sample lines. The persona decides. Now and then a feeling comes by itself, picked by a model from who the persona is (`agent/unprompted.py`).
- **It never clings.** No guilt at a goodbye, nothing meant to keep someone chatting.
- **When unsure, it stops.** An unclear delivery is held, not repeated; a memory that cannot be opened is never replaced.
- **Keys and the memory file are encrypted; the persona's own files are readable,** so they can be edited. All of it is closed to other accounts on the computer.

## Not tried yet

1. **Ollama.** Local models were tried with LM Studio. `llama-server` got only single requests, Ollama only made-up answers.
2. **The server guide from start to finish** on a fresh server, including `lock-files` there.
3. **macOS.** It should work like Linux; nobody has run it.
4. **Costs.** The limits are $5 a day and $60 a month. What a normal day costs is not measured.
5. **Languages other than English and Korean.** Some privacy and name checks know those two best.

## Known weak spots

- **Readable working copy.** While a persona runs, `data/.vault/` and `data/memory/agent_state.json` hold its memory, chats and moods unencrypted, closed to other accounts. A normal stop removes them once `vault.enc` is seen to hold everything (`PrivateVault.close`); after a crash they stay until the next normal stop. Use disk encryption. Encrypting the working copy too would mean changing how the whole program reads its files.
- **The memory key.** Losing it loses the memory. `python scripts/maintain.py show-memory-key` shows it; it belongs in a password manager.
- **Long functions.** 15 are over 120 lines, the longest `determine_image_scene` in `agent/photo_writing.py`. Split one when you have to change it.
- **Old wording.** A few comments and one label in `/health` mention GitHub Actions, which this base does not use to run a persona.

## Before you rely on it or pass it on

- **Licence.** [LICENSE.md](../LICENSE.md) is the PolyForm Noncommercial License 1.0.0. Commercial use needs a separate agreement with the owner.
- **Name.** On 22 December 2026 no product called Unscriptle turned up on GitHub, PyPI or as a .com, .ai or .app domain. That is not a legal trademark check, and no domain has been registered as part of this work.
- **Law and platform rules.** Privacy law, the rules for AI companions and the terms of Bluesky, Telegram, OpenRouter and Kie.ai have not been checked by a lawyer.
- **People get attached.** A persona that remembers and feels can come to matter a lot to its owner. Say so openly to anyone you give it to, give it to adults only, and keep stopping easy: Ctrl+C on a computer, `systemctl stop persona` on a server, `/checkins off` for no first messages.

## Next steps, in this order

1. Make a test persona with new accounts made only for it, and a low daily limit in Settings.
2. To try only the private chat, leave the Bluesky handle and app password empty. With an account: in Settings, switch off "Posts on Bluesky", "Replies to people", "Likes", "Reposts", "Follows" and "Bluesky direct messages". Start it and try only the private chat. There is no switch for tidying its own Bluesky page: it can still edit its name, bio and pictures there, delete or pin its own posts, and mute, block or unfollow people.
3. Send `/health`: it shows how it runs and what it has spent.
4. Switch the Bluesky options on one at a time and look at the first posts yourself.
5. Let it run for a few days, then write the real cost per day into the README.
