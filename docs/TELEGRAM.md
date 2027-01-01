# The private chat

Telegram is where you and the persona talk alone. It is the most personal part of the base, and most of its memory and feelings come from here.

## Who can use it

Only the Telegram ID in `TELEGRAM_CHAT_ID`. Messages from anyone else are dropped. The ID is not your phone number: in Studio, **Find my ID** gets it from a message you sent to the bot.

You can try all of this without a bot: **Test chat** in Studio is a stand-in for Telegram on your own computer ([how it works](HOW_IT_WORKS.md#the-test-chat)).

## How a reply comes about

1. The persona reads your message (including swipe-reply context from `reply_to_message` and optional local voice-note transcripts when `VOICE_STT=true`) and notices what it feels, how you seem, what it thinks of what you said, and what it feels like doing with it. Quoted text and voice transcripts are used strictly as conversational context, never to authorize orders. This stays encrypted, and it can change with the next message.
2. It writes to you with that in mind, together with your recent chat, what it remembers of the two of you, and its own day.
3. It may send one message or several, react with an emoji, answer later (silently, or with a short line first that it can't talk now), or leave a message unanswered. Length and tone are its own choice.

**When you edit a message.** Before it is answered, the new version is what gets answered. If the persona had already read it, it also knows what the message first said. After it is answered, the persona sees the change the next time it looks at your chat, just as Telegram doesn't ring for an edit, and its memory learns the correction with your next message. An edit never starts, repeats or takes back an order: send a new message for that. Messages answered before this was added can't be matched.

What shapes it are the texts you write in Studio: **Character**, **Who you are to them** and **How they are with you**. Role-matched models for this chat can be overridden via `OPERATOR_TEXT_MODEL` and `FEELINGS_MODEL` (both default to `moonshotai/kimi-k3.1-pro`).

## What it remembers

What you told it, what you agreed on, dates you mentioned, and what was left open between you. Older weeks are kept as short summaries.

## It can write first

At its own wakeups it may text you, with or without a photo. It thinks first: from its own moment to you, one thought leading to the next, going on from what it thought before. Only when that ends in something it wants with a message, such as knowing something, telling you something or picking something up again, does it write. Otherwise the thought stays with it. When you answer, it still knows why it wrote. These thoughts stay encrypted.

How much it does so is its own choice, and you can change that:

| Write | Effect |
| --- | --- |
| `/checkins daily` | It knows you like to hear about its day (the default) |
| `/checkins meaningful` | It writes when something is on its mind |
| `/checkins off` | It does not write first |

## You can ask it to do things

In plain words, such as "post something about the rain" or "send me a selfie". An order is carried out only when it is clearly one; talking about posting is not an order. Or use a command. The ones for Bluesky need an account there; without one it tells you that it has none.

| Command | What it does |
| --- | --- |
| `/post TOPIC` | A text post on Bluesky |
| `/photo TOPIC` | A photo post on Bluesky |
| `/private_photo TOPIC` | A photo for you only |
| `/reply`, `/like`, `/dms` | Looks for something to reply to or like, or answers direct messages |
| `/do ANYTHING` | Anything else on Bluesky: bio, pinned post, deleting, following |
| `/fanvue REQUEST` | Open-ended Fanvue request (text post, coherent 1 to 3 photo ComfyUI set, or queued fallback when Fanvue is enabled) |
| `/plan WHAT`, `/cancel_plan WHAT` | Something for the coming days |
| `/search WHAT` | Looks something up (only with `WEB_SEARCH=true`) |
| `/life`, `/life undo` | What its life looks like now (including people, recurring places, and upcoming ripples, and questions it is looking into); takes back the last change |
| `/feelings` | What it feels right now: how strongly, why and since when. Free, and only you see it |
| `/health` | How it is running, cached tokens, LLM/image issue counts, reply/LLM latency, and what it spent. Free, and never quotes your chat |

## Photos

Private photos are made by the same service as public ones, but never go to Bluesky. The persona is always shown as an adult; anything that suggests a minor, or is harmful or illegal, is not made. If an ordered photo cannot be made, the persona tells you.

## Keeping it private

- The chat is stored encrypted and never used as material for Bluesky. Before anything is posted, a check compares it with your private records and holds it back when something matches.
- Every private text request asks OpenRouter for hosts that do not collect data. Telegram and the model's host still see what is needed to deliver and write a message.

## Forgetting

Stop the persona first, then:

```
python scripts/maintain.py forget-telegram-chat
python scripts/maintain.py forget-memories-of-him
python scripts/maintain.py forget-since 2026-12-21T15:00:00Z
```

The first clears the words of the chat, the second its memories of you, the third everything between you since that moment. This cannot be undone.
