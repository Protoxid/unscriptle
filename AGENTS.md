# Rules for anyone who changes this code, people and coding agents alike

1. **Never start it live as a test.** `--daemon`, `--auto`, `--force-action`, `--telegram-only`, `--ask-operator`, `--check-operator`, `--consolidate` and `--daily-summary` post, message or spend for real. Use `python scripts/run_tests.py` and `--status`. `--preview` publishes nothing but costs money.
2. **Never print or commit** keys, anything from `data/`, private chats or `persona/`. Characters lie in `characters/`, one folder each (`agent/places.py`); that is as private.
3. **A failing test first,** then the change, then the whole suite.
4. **Nothing hardcoded.** Who the persona is comes from `persona/`, settings from `.env`. No preset hobbies, routines, home, job or friends: the persona chooses them.
5. **Do not force behaviour.** Prompts give facts and room, not scripts, quotas or sample lines. No code may set a mood, demand a length, or make the persona cling to the operator. The one exception, asked for by the owner: `agent/unprompted.py` rolls when a feeling comes over the persona by itself and how strong it is; a model picks which, and no feeling may be named or preferred in code.
6. **Keep the fixed limits in README.md** ("What is fixed"): openly an AI, adult, private stays private.
7. **Fail closed.** An unclear delivery is held, not repeated. A memory that cannot be opened is never replaced. If the privacy check stops a text, fix what it compares, with a test; do not loosen it.

**Wording of prompts.** They are written with "she" for the persona and "he" for the operator, and `worded()` in `agent/persona.py` turns that into the pronouns of the persona at hand. Wrap a value that goes into such a text in `⟦…⟧`, so its own words are not changed.
