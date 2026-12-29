# Changelog

What changed in each version, newest first. Studio shows this list when there is a newer version than yours.

Before 1.0.0 the middle number goes up when something new is added, the last one when only something was repaired.

## 0.3.1 - 2026-12-29

- Studio no longer opens a second time while it is open: on Windows, the link of the second one was refused. It now says that Studio is open already

## 0.3.0 - 2026-12-29

- Local models: text can come from a model on your own computer, through LM Studio, llama.cpp or Ollama, for all steps or only some
- Studio has a test chat that works like Telegram, with a copy of the character's memory or an empty one; nothing from it reaches Telegram, Bluesky or the real memory
- Studio can start a character from a character card (PNG, JSON or CHARX), as SillyTavern and similar programs share them
- Studio can test your own ComfyUI, and there is a [guide](docs/COMFYUI.md). A workflow in which the prompt has no clear place is no longer used: it could draw an unrelated picture
- Notes a model makes up, such as [PHOTO_SENT], no longer end up in the chat
- A character's folder can be renamed in Studio, under Launch
- Studio has a new look and a logo
- The character notices when you edit a Telegram message
- Something the character read on the web can leave it with a question, which it looks into on another day (only with web search on)
- Chance no longer brings the same kind of event again and again: it sees everything it brought in the past month
- Versions have numbers and a changelog, and Studio's notice about a new version shows it

## 0.2.0 - 2026-12-26

- Studio opens with a double-click on Windows, and starts and stops characters
- Studio says when there is a new version
- Now and then a feeling comes over the character by itself, for no clear reason
- The character decides what it is wearing, and photos, chat and daily life keep to it
- Private messages no longer drift into neat capitals and full stops
- Selfies show only the clothes that are in the picture
- Repairs to photos, privacy checks, sending messages and saving the memory

## 0.1.0 - 2026-12-24

- First public version: a character that chats on Telegram, can post on Bluesky, and has a memory, moods and a life of its own
- When it cannot talk now, it can say so and answer later
