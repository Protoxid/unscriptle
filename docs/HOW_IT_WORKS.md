# How it works

## One wakeup

`agent/daemon.py` keeps running. It answers Telegram at once, and wakes the persona at the time it chose itself. A wakeup (`agent/wakeup.py`) goes like this:

1. **Look.** Time and weather at home, its life, fictional people (including who knows whom), recurring places, plans, hopes, delayed follow-ups (`ripples`), feelings, memories that fit, and what is new on Bluesky (`candidates.py`). Without a Bluesky account (`config.uses_bluesky`) that part, and every action there, is left out.
2. **Chance.** Dice decide whether something happens that it did not choose, and how lucky and how big it is. A separate model works out what fits for fictional people, places, delayed consequences, and chance (`her_people.py`). It is shown what chance brought in the past month, so that the same thing does not keep coming back.
   Now and then a feeling also comes by itself, about once a day (`unprompted.py`, `UNPROMPTED_FEELINGS_PER_DAY`, 0 turns it off). Dice decide when and how strongly; `FEELINGS_MODEL` picks which one from who the persona is and how things stand with its owner. It is kept as private and has no reason given.
3. **Decide.** One model call decides what has been going on, how it feels now and what it does: post, reply, text you, post to Fanvue (`post_fanvue` when `config.uses_fanvue`, [FANVUE.md](FANVUE.md)), or nothing, and when to look again (`mind.py`).
4. **Do.** Another model writes the text. Structural cadence checks (`habits.py`) surface repeated question-ending or agreement-opening ruts without forcing scripts. A review checks facts, privacy and safety, and may ask for one rewrite (`discussion.py`, `validator.py`, `privacy_guard.py`).
5. **Send once.** Every delivery is written down before it is sent and confirmed afterwards. An unclear one is held for you, never repeated (`delivery.py`).
6. **Remember.** Moments, feelings and what was said go into the encrypted memory (`continuity.py`, `mind_state.py`, `life.py`, `vault.py`). At night the day becomes a diary entry and an encrypted daily snapshot is saved under `data/snapshots/` (`consolidator.py`). Memory recall (`memory_index.py`) uses a disposable SQLite FTS5 index covering life, mind, people, places, resolved ripples, chapters, conversations, and diary entries, with strict SQL scope isolation; setting `SEMANTIC_MEMORY=true` adds optional local multilingual vector search via `fastembed` merged with Reciprocal Rank Fusion.
   What the persona is wearing is one of those notes (`wearing` in `mind_state.py`). It stays the same in photos, in the chat and through the day until the persona changes clothes: by its own choice, because of something in the chat, or for a photo that was really sent. No outfit comes from code. A photo is drawn with only the pieces its frame shows, because a picture model draws everything it reads; the note keeps them all. Clothes from the private chat never reach a public photo or post. Adult Fanvue shoots are isolated from everyday `wearing` and `saved_looks`. The picture model draws from words, so small details can still differ.

   With `WEB_SEARCH=true` the persona can look things up. Something it really read may leave it with a question of its own. It looks into that on another day, keeps what it found with the pages it is from, and may tell you or let it go (`reading.py`, `wonder` in `life.py`). It picks the questions, and code only accepts one when there was something to read, and an answer when the pages are in front of it. A phrase with a private detail in it is never searched. It searches at most once per wakeup, and each phrase at most once a day.

## Why it is built this way

- **It has its own view before it answers.** Language models agree and validate far more than people do, and telling them to do it less does not help ([ELEPHANT](https://arxiv.org/html/2505.13995v2)). So the persona first settles what it thinks and feels.
- **It thinks before it texts you first.** A model that is given a scene and asked for a message describes the scene. So one call follows the thought and settles what the message is for (`think_of_him` in `private_writing.py`), and a second one, which gets that purpose, writes it. No purpose, no message.
- **It keeps loose ends.** What is unfinished keeps coming back to people until there is a plan for it ([Masicampo & Baumeister](https://pubmed.ncbi.nlm.nih.gov/21688924/)).
- **Feelings last and mix.** People feel something about 90% of the time, often good and bad together ([Trampe et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0145450)).
- **Nothing clings.** Many companion apps answer a goodbye with guilt or a hook ([De Freitas et al.](https://www.arxiv.org/pdf/2508.19258)). This one has no code for that.

## The persona's files

Each persona has a folder of its own, `characters/NAME`, with `persona/`, `data/` and `.env`. `agent/places.py` settles which one a command is for, before anything is read: the one named with `--persona NAME`, else one lying loose in the program's folder, else the only one there is. With several and no name it stops. The program reads no other persona's `.env`, and each backs up to its own branch.

`persona/persona.json` holds the facts, `persona/prompts.json` your texts, `persona/pictures/` the reference pictures. Studio writes all three as readable files, closed to other accounts, so you can also edit them by hand. Files that an older version encrypted (`sealed.py`) still work; `python scripts/maintain.py unlock-files` makes them readable. Until they exist, `persona.example/` is shown and nothing can go live.

Everything else about the persona is decided and changed by the persona itself, and lives in the memory.

## Languages

**Character cards** (`studio/cards.py`): Studio reads cards of version 1, 2 and 3 from a PNG, a JSON or a CHARX file. Nothing in them is run, no link in them is opened, and nothing is saved before you press Save.

- **Taken over:** the name, the description and the personality. They fill in the form, and you can change them there. `{{char}}` becomes the name and `{{user}}` becomes "your human".
- **Offered, not taken over:** the scenario and the notes about the world. A character here chooses its own home, work and friends, so you add only what has to be true from the start.
- **Left out:** greetings, example lines, instructions for the model, and the picture. You add pictures under Appearance.
- **Adults only:** a card that describes someone under 18 is refused. The check reads ages and a few words, so it can miss something; you are responsible for what you import. A card has no birthday, so you always type that yourself.

`agent/languages.json` lists the languages Studio offers and how to recognise each. The persona reads and writes the ones you pick; posts in others are passed over. Some privacy and name checks know English and Korean wording best. In other languages the comparison with your private records still works, but look at the first posts yourself.

## Settings

Studio shows the usual ones, including role-matched model overrides (`ORCHESTRATOR_MODEL`, `OPERATOR_TEXT_MODEL`, `FEELINGS_MODEL`, `PEOPLE_MODEL`, `CLASSIFIER_MODEL`, `VISION_MODEL`, `FALLBACK_TEXT_MODEL`, `POST_TEXT_MODEL`, `PRIMARY_TEXT_MODEL`), local extras (`VOICE_STT`, `SEMANTIC_MEMORY`, and the `COMFYUI_…` ones, see [COMFYUI.md](COMFYUI.md)), and Fanvue (`FANVUE_…`, see [FANVUE.md](FANVUE.md)). All settings, with their defaults, are in `agent/config.py`; each can be set in the persona's `.env`.

**Local models** (`agent/local_llm.py`): `LOCAL_LLM_URL` is the address of LM Studio, `llama-server` or Ollama, on this computer or in your own network; any other address is refused. `LOCAL_LLM_MODEL` does every step that has no model of its own, and `local/NAME` puts one step on a local model. `LOCAL_LLM_THINKING` lets it think first, `LOCAL_LLM_TIMEOUT` is the longest wait in seconds. These calls carry no key and are booked at no cost. After a local model only another local one is tried, so private text does not go online because a server at home is off. Web search always runs at OpenRouter.

Before going live, `python agent_runner.py --preflight` checks keys, configured OpenRouter models, and accounts read-only at zero spend. `scripts/eval_live.py` runs isolated offline suites (`privacy`, `cadence`, `world`, `multi_turn`) and opt-in budget-capped live model checks against the synthetic cases in `scripts/eval_fixtures.json`.

## Starting and stopping

**Start** in Studio runs the same command as by hand, `agent_runner.py --daemon`, in the background (`studio/running.py`). The character holds a line to Studio, its standard input. When the line closes it saves and ends by itself: after **Stop**, when Studio closes, and also when Studio crashes. So nobody runs without a window that shows it. What the program printed is in the character's `data/last_run.log`: counts and kinds of errors, no texts. A file called `lives_elsewhere` in the data folder keeps a copy that moved to another computer from starting.

`start-studio.bat` makes a Python environment in `.venv` inside the folder, installs `requirements.txt` there when it changed, and opens Studio. It starts no character.

## The test chat

**Test chat** in Studio runs the same program with another address for Telegram: a small stand-in on your own computer (`studio/chat.py`). So typing, several messages, reactions, answering later, edits, replies, photos and commands go through the same code as on Telegram. Voice messages, links and stickers cannot be sent there.

- **It needs** the identity, the character text and the OpenRouter key. No Telegram bot, and it works while the real character runs, here or on a server.
- **Its memory is its own,** in `data/test_chat`: empty, or a copy of what the character knows at that moment. It is deleted when the test ends, when Studio closes, or the next time the page looks after a crash. What happens in a test never reaches the real memory.
- **Nothing goes to Telegram or Bluesky,** and there are no backups. What the models, photos and web searches cost is real. Each test counts it from zero, or from the copied memory, so it is not in the real character's total.
- **The chat itself** is only in Studio's memory. It is gone when Studio closes.

## New versions

When Studio's page opens, `studio/updates.py` asks GitHub for `CHANGELOG.md` and compares it on your computer with the one you have; the question does not say which version that is, or anything about you. If there are newer ones, **Updates** in the side bar becomes **New version available** and shows what is in every version since yours and what to do. Nothing is installed by itself. The switch for it is in the same window. A copy from another repository, or on a branch of its own, hears of new versions too, but gets no steps. The newest heading in `CHANGELOG.md` is the version, and it is written nowhere else (`agent/version.py`); `python agent_runner.py --version` prints it.

## When something is stuck

| What you see | What to do |
| --- | --- |
| `[Daemon] Not started: …` | The text after it names the reason |
| "delivery is unconfirmed" in `/health` | `python scripts/maintain.py pending`, check by hand whether it arrived, then `resolve-delivery` with `--receipt` or `--abandon` |
| An interrupted order | `python scripts/maintain.py interrupted-orders`, then `resolve-operator NUMBER --evidence "checked"` |
| "does not say that it is an AI" | Give the new Bluesky account a display name once; the label and the words are added by themselves |
| The memory cannot be opened | The `DATA_ENCRYPTION_KEY` in `.env` is not the one it was made with. Never delete `data/vault.enc` to get past this |
