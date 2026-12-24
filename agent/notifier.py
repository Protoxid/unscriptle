"""the persona's Telegram line to her operator.

The parts: telegram_transport (the Bot API: messages, photos, updates), telegram_inbox (his waiting messages and her
answers), telegram_orders (what he asks her to do) and telegram_outreach (what she or the system sends first).
Import ``notifier`` from here; the other names stay importable too.
"""
from __future__ import annotations

from . import telegram_inbox, telegram_orders, telegram_outreach, telegram_transport
from .facade import share
from .telegram_inbox import TelegramInbox
from .telegram_orders import TelegramOrders
from .telegram_outreach import TelegramOutreach
from .telegram_transport import TelegramTransport, _photo_file_id, TELEGRAM_OUTBOX_FILE


class OperatorNotifier(TelegramTransport, TelegramInbox, TelegramOrders, TelegramOutreach):
    """Handles communication between the persona and the operator."""


notifier = OperatorNotifier()

share(__name__, telegram_transport, telegram_inbox, telegram_orders, telegram_outreach)
