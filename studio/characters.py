"""Every character Studio can open. Each has a folder of its own, so none of them mixes with the code or with another."""
from agent import places, sealed

from .store import Refused, Store

INSIDE = "."  # the one loose in the program's folder, from before characters had their own; never a folder's name


class Characters:
    def __init__(self, inside: Store, first: str = ""):
        self.inside, self.first = inside, first  # first: the one Studio was started for
        self._open = {}

    def _all(self) -> list:
        there = self.inside.home.is_dir() or self.inside.env_file.is_file() or (self.inside.data / "vault.enc").is_file()
        return [*([INSIDE] if there else []), *places.names()]

    def _store(self, name: str) -> Store:
        return self.inside if name == INSIDE else Store.at(places.shelf() / name)

    def open(self, name) -> Store:
        if name not in self._all():
            raise Refused("Choose a character first." if not name else "This character is not there any more.")
        if name not in self._open:
            store = self._store(name)
            store.lock()
            self._open[name] = store
        return self._open[name]

    def list(self) -> list:
        rows = []
        for name in self._all():
            store = self._store(name)
            try:
                called = store.called()
            except Refused:  # opening it says why
                called = ""
            rows.append({"id": name, "name": called or ("New character" if name == INSIDE else name), "folder": str(store.home.parent)})
        return rows

    def start(self) -> str:
        """The one to show at once, "" when the page has to ask."""
        there = self._all()
        return self.first if self.first in there else there[0] if len(there) == 1 else ""

    @staticmethod
    def _free(typed) -> str:
        name = places.folder_name(typed)
        if not name:
            raise Refused("A name with letters or numbers is needed, at most 40 of them.")
        if (places.shelf() / name).exists():
            raise Refused(f"There is a folder called {name} already. Choose another name.")
        return name

    def rename(self, old, typed) -> str:
        """Give a character's folder another name; returns it. Nothing inside changes. Only for one that does not run."""
        if old == INSIDE or old not in self._all():
            raise Refused("Only a character with a folder of its own can be renamed.")
        if places.folder_name(typed) == old:
            return old
        name = self._free(typed)
        try:
            (places.shelf() / old).rename(places.shelf() / name)
        except OSError:
            raise Refused("The folder could not be renamed. Close it in Explorer or another program that uses it, then try again.") from None
        self._open.pop(old, None)
        if self.first == old:
            self.first = name
        return name

    def create(self, typed) -> str:
        """Make the folder of a new character; returns its name."""
        name = self._free(typed)
        folder = places.shelf() / name
        folder.mkdir(parents=True)
        sealed.only_me(folder)
        (folder / "persona").mkdir()
        return name

    def keep_apart(self, store: Store, bot: str = "", handle: str = "") -> None:
        """Refuse a Telegram bot or Bluesky account that another character uses: each would take the other's messages."""
        for name in self._all():
            other = self._store(name)
            if other.home == store.home:
                continue
            try:
                theirs, called = other.env().get("TELEGRAM_BOT_TOKEN"), other.called() or name
                account = other.handle()
            except Refused:  # it cannot be opened here, so it cannot run here either
                continue
            if bot and bot == theirs:
                raise Refused(f"{called} uses this Telegram bot already. Each character needs a bot of its own: make one with @BotFather.")
            if handle and handle.strip().lower() == account.lower():
                raise Refused(f"{called} uses this Bluesky account already. Each character needs an account of its own.")
