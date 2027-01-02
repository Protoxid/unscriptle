<img src="studio/page/logo.svg" alt="" width="72" height="72">

# Unscriptle

An empty, openly artificial character that lives on its own. Nobody scripts it: it talks with you privately on Telegram, posts on Bluesky or Fanvue if you want it to, remembers, has moods, and decides for itself what to do. This repository has no character in it. You make one.

[![Support me on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/protoxide)

> **This is a beta, and you use it at your own risk.** It writes, posts and spends money on its own, within the limits you set. You are responsible for your character, your accounts and your costs. It comes without any warranty, and the author is not liable for what it does, as far as the law allows. See [LICENSE.md](LICENSE.md).

## Start

You need [Python](https://www.python.org/downloads/) 3.11 or newer, an [OpenRouter](https://openrouter.ai) key or a [model on your own computer](#a-model-on-your-own-computer), and a Telegram account. A [Kie.ai](https://kie.ai) key (for photos) and Bluesky or Fanvue accounts are optional.

**1. Open Studio**, the local page where you make the persona.

**On Windows:** [download the ZIP](https://github.com/Protoxid/unscriptle/archive/refs/heads/main.zip), unpack it, and double-click `start-studio.bat` in the folder. The first time it installs what is needed, inside that folder. Windows may ask whether you trust the file, because it came from the internet.

**Anywhere, with Git and a terminal:**

```
git clone https://github.com/Protoxid/unscriptle.git
cd unscriptle
pip install -r requirements.txt
python studio.py
```

It opens in your browser and runs only on your own computer. The address is new each time, so open it from the Studio window, not from a bookmark. Leave that window open while a character runs.

**2. Fill in the steps.** Give the character a name; it gets a folder of its own. Or press **Create from a character card** and pick a card from SillyTavern or a similar program (PNG, JSON or CHARX): Studio fills in what the card says, and you check it and add a birthday. Then:

| Step | What you do there |
| --- | --- |
| Identity | Name, birthday, pronouns, languages, time zone |
| Character | What they are like, in your own words |
| Private chat | Who you are to them, and the Telegram bot |
| Appearance (optional) | Reference pictures and the Kie key |
| Accounts | The OpenRouter key if a model runs there, plus Bluesky or Fanvue if you use them |
| Settings (optional) | Spending limits, models, a local model, what is allowed |
| Test chat (optional) | Try the character out in the browser, before or without Telegram |
| Launch | Creates the memory, then starts and stops the character |

**3. Save the memory key** in a password manager. It is the only key to the persona's memory, and nobody can restore it. On Windows a button on the Launch page shows it in a window of its own. Elsewhere: `python scripts/maintain.py show-memory-key`.

**4. Go live** with **Start** on the Launch page. From then on the character answers you, may post on Bluesky, and spends money within your limits. The same in a terminal:

```
python agent_runner.py --status     # offline: shows the state, sends nothing, costs nothing
python agent_runner.py --preflight  # read-only check of keys, configured models, and accounts (zero spend)
python agent_runner.py --daemon     # live: answers you, may post on Bluesky, spends money within your limits
```

With several characters, add `--persona NAME` to every command. Studio's last page shows them ready to copy.

## Every day

| You want to | Do this |
| --- | --- |
| Stop the persona | **Stop** on the Launch page in Studio, or Ctrl+C in the Studio window: that stops everyone started there and closes Studio. In a terminal of its own: Ctrl+C, then wait for "Stopped; everything is saved." |
| Change who they are, or a setting | Change it in Studio, or edit the files in `persona/`. Then stop and start the persona |
| Update the program | Studio says when there is a new version and shows what is in the [changelog](CHANGELOG.md). Stop the persona, close Studio, run `git pull`, then start again. Without `start-studio.bat`, also run `pip install -r requirements.txt` |
| Update without Git | Unpack the [new ZIP](https://github.com/Protoxid/unscriptle/archive/refs/heads/main.zip) into a new folder, and move `characters/` from the old one into it. `start-studio.bat` installs the rest; elsewhere run `pip install -r requirements.txt` there |
| Try something out | **Test chat** in Studio works like the chat on Telegram, with a memory of its own that is deleted afterwards. It uses the same models as the real chat and costs the same |
| See how it is running | Send `/health` to the bot. It is free |
| See what it feels, and why | Send `/feelings` to the bot. It is free too |
| Leave it on day and night | Use a small server: [deploy/README_VPS.md](deploy/README_VPS.md) |

The persona lives only while the Studio window it was started from, or its own `--daemon`, is open and the computer is awake. Changes count only after a restart. Never run two copies of one persona at once. Different characters can run side by side, each with its own Telegram bot.

## What it does

- **Private Telegram chat.** The heart of it. The persona answers you, in one message or several, with an emoji, later, or not at all. It remembers what you said, understands swipe-replies to earlier messages, can transcribe voice notes locally when `VOICE_STT=true`, keeps track of what you agreed on and what was left open, has feelings about it, texts you first when it wants to, and carries out what you ask it to do. How it writes is its own choice, shaped by your texts in Studio. Only your own Telegram account is answered. [docs/TELEGRAM.md](docs/TELEGRAM.md)
- **Bluesky, if you want it.** Posts, replies, quotes, likes, follows and direct messages, each decided in the moment, with a second model checking a text before it goes out.
- **Fanvue, if you want it.** Posts through Fanvue's official OAuth 2.0 API (autonomous timing, audience tier and optional PPV pricing, or open-ended Telegram requests). Generates coherent 1 to 3 photo sets via local ComfyUI when online and falls back to single photos from `persona/pictures/fanvue_queue/` when offline. [docs/FANVUE.md](docs/FANVUE.md)
- **A life.** Home, work, friends and past start undecided. The persona chooses them, keeps them consistent, meets fictional people who know each other and have lives of their own, returns to recurring places, experiences delayed consequences from earlier events, and has things happen to it by chance.
- **Real time and weather.** Both come from the place it lives in. Until its home names a town, they come from the city of its time zone. Studio suggests the time zone of your computer; choose another if the persona lives elsewhere.
- **Photos.** Made by Kie.ai (GPT Image 2.6) from your reference pictures, with optional local ComfyUI fallback on soft refusal or Kie unavailability, and Seedream 5.5 fallback if GPT Image still refuses; see below. [docs/COMFYUI.md](docs/COMFYUI.md) explains how to use your own ComfyUI.
- **An encrypted memory.** One file, `data/vault.enc`, opened only by your memory key, with rolling encrypted daily snapshots under `data/snapshots/` created during nightly consolidation. Search uses disposable local SQLite FTS5 (`memory_index.db`), with optional local multilingual vector recall when `SEMANTIC_MEMORY=true`.

## Photos

Without reference pictures the persona takes no selfies. Two are needed: the **face from the front** and the **whole body**. More faces, such as smiling or from the side, are optional.

- **Choose plain pictures:** everyday clothes, normal light, no retouching. Every photo takes after them.
- **What each photo uses:** a selfie at arm's length uses the face pictures. Mirror and self-timer photos use the face and the body. A close-up without the face uses the body picture.
- **Rooms:** pictures of the persona's rooms are optional. They keep a room the same from photo to photo, until the persona moves home.
- Image models follow references closely but not perfectly, so a photo can still differ.
- Photos for Bluesky and Fanvue are checked by a second model before they are posted.
- **Local ComfyUI:** [docs/COMFYUI.md](docs/COMFYUI.md) covers setup, and [training-photoreal-character-lora](https://github.com/Protoxid/training-photoreal-character-lora) is a companion agent skill for training a photorealistic character LoRA.

## What it costs

You pay the services directly: OpenRouter for thinking and writing, Kie.ai a few cents per photo. The limits are $5 a day and $60 a month unless you change them in Studio, and everything paid stops when one is reached.

### A model on your own computer

Text can also come from [LM Studio](https://lmstudio.ai), [llama.cpp](https://github.com/ggml-org/llama.cpp) or [Ollama](https://ollama.com). That is free, and what it reads stays with you. Start the server in that program, then press **Find local models** under Settings in Studio.

- **For everything:** fill in "Model for everything". Then no OpenRouter key is needed, unless web search is on.
- **For some steps:** leave that empty and write `local/NAME` at the steps you want, such as the private chat.
- **Load it with room for 32,768 tokens or more.** LM Studio calls this the context length, `llama-server` has `-c 32768`, and Ollama reads `OLLAMA_CONTEXT_LENGTH`. Ollama often starts with much less, and then the character forgets what stood at the beginning.
- **To see pictures,** the model has to be made for that. Otherwise give "Looking at pictures" another one.
- **Nothing moves to the cloud by itself.** If the local model does not answer, the character waits and tries again later.

Small models write less well and keep to a character less closely than the large ones online. The computer with the model has to stay on. Photos still come from Kie.ai or ComfyUI.

## What is fixed

These are part of the base. Do not remove them:

- **It is openly an AI.** A Bluesky account carries the bot label and says so in its bio; until it does, nothing is done there. Asked directly, the persona never claims to be human.
- **It is an adult.** A persona under 18 is refused.
- **Your private chat stays private.** Texts for Bluesky are checked against it before they go out.
- **It does not promise real meetings, and its fictional work is never sold as real expertise.**
- **It does not hold on to you.** There is no code that makes it guilt you, chase you or keep you chatting.

You are responsible for what your persona does: follow the terms of Bluesky, Telegram, OpenRouter and Kie.ai and the law where you live, and do not model a persona on a real person without their consent.

## Architecture

```mermaid
flowchart LR
    Studio["Studio (local web UI)"] --> Config["characters/NAME (.env, persona/, data/)"]
    Daemon["agent_runner.py --daemon"] --> Mind["Mind (agent/mind.py)"]
    Mind --> Prompts["Prompt modules (agent/prompts/)"]
    Mind --> Memory["Encrypted Vault + FTS5 Index"]
    Daemon --> Private["Private Chat (Telegram)"]
    Daemon --> Public["Public Life (Bluesky)"]
    Daemon --> Fanvue["Fanvue OAuth + Queue"]
    Private --> Images["Image Engine (GPT Image -> ComfyUI -> Seedream)"]
    Public --> Images
    Fanvue --> Comfy["Local ComfyUI (1-3 photo sets)"]
    Daemon --> LLM["OpenRouter or Local LLM (LM Studio / llama.cpp / Ollama)"]
```

## Where things are

A character never mixes with the code. Each has its own folder, `characters/NAME`, and git ignores all of them; `UNSCRIPTLE_FOLDER` as an environment variable names another place.

| In the character's folder | What | On the disk |
| --- | --- | --- |
| `persona/` | Facts, texts, pictures | Readable, so you can edit them by hand |
| `.env` | Keys and settings | Keys encrypted, settings readable |
| `data/vault.enc` | The memory, with your private chat | Encrypted |
| The rest of `data/` | Recent public activity, a log, the costs | Readable |

A persona made before characters had their own folders lies loose in this folder, next to the code. It keeps working there, is never committed, and is the one that runs when you name none.

| In this folder | What |
| --- | --- |
| `studio.py`, `studio/` | The local web page |
| `agent/` | The program |
| `scripts/maintain.py` | Tools: memory key, uncertain deliveries, forgetting, moving. `--help` lists them |
| `docs/` | [How it works, and what to do when something is stuck](docs/HOW_IT_WORKS.md), [the private chat](docs/TELEGRAM.md), [ComfyUI](docs/COMFYUI.md), [Fanvue](docs/FANVUE.md), [handoff](docs/HANDOFF.md) |

Tests run offline, without keys and without sending anything: `python scripts/run_tests.py`

Optional synthetic evaluation harness (offline suites plus opt-in live model checks in an isolated temp folder with a hard budget cap): `python scripts/eval_live.py --suite cadence` (see `scripts/eval_fixtures.json`).

## How your data is kept

- **Keys** are encrypted for your account: on Windows only your Windows account can open them; on Linux and macOS a key file in your own account does (`~/.config/unscriptle/seal.key`). Studio never shows a saved key again, and a key goes only to the service it belongs to.
- **The private chat and the memory** are in `data/vault.enc`. While the persona runs, a readable working copy lies in `data/`. A normal stop removes it, once `vault.enc` is known to hold all of it, so `--status` shows no mood until the next start. After a crash or a forced end the copy stays until the next normal stop.
- **The persona's files** are not encrypted. If an older version encrypted them, `python scripts/maintain.py unlock-files` opens them.
- **Other accounts** on the computer cannot open `persona/`, `data/` or `.env`.
- **What this does not cover:** programs you run under your own account can open what you can open, and deleted files can sometimes be recovered from a disk. Use disk encryption such as BitLocker as well.

### Backup

With the persona stopped, copy its whole folder, and keep the memory key in a password manager. The folder alone is not enough: the keys in `.env` open only in this account. A new Windows installation, or a password reset by someone else, can make them unreadable too. Then enter the keys again, with the memory key as `DATA_ENCRYPTION_KEY=…` in `.env`.

To move a persona to another computer, follow step 3 of [deploy/README_VPS.md](deploy/README_VPS.md).

## Licence

Free to use, change and share for noncommercial purposes, under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). Personal, hobby, and noncommercial testing are permitted. Commercial use, including operating a monetized Fanvue creator account with this software, requires separate commercial permission from the author. To request a commercial license, open a [GitHub Issue](https://github.com/Protoxid/unscriptle/issues) labeled `licensing` or contact the repository owner via GitHub. The libraries in `requirements.txt` have licences of their own.
