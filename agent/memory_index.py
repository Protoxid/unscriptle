"""Search over her memories: a full-text index that is derived from her files and can be thrown away at any time.

The JSON and JSONL files in the vault stay the only record. The index next to them (``memory_index.db``) is never saved
into the vault; it follows every change of a file, and is built anew when it is missing, damaged or from another version.

Every row is public or private, and a private row has an owner (``operator``, or ``private:<did>`` for one person's
messages). ``search_public`` can return public rows only: that is a condition of its SQL, not of its callers.

What goes in is listed in the ``*_rows`` functions below. Left out on purpose: her current private life details (always
in the private prompt anyway), her inner thoughts, raw evidence, and Bluesky private messages of other people.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import math
import re
import sqlite3
from array import array
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from .storage import file_lock
from .vault import MEMORY_INDEX as FILE_NAME

VERSION = 3  # raise it whenever the tables or the rows change
CANDIDATES = 300
PASSAGE = 400
RRF_K = 60
SEMANTIC_MIN_SCORE = 0.35
SEMANTIC_BACKFILL_LIMIT = 400

# How much a kind of memory counts next to how well it matches and how recent it is.
WEIGHTS = {"memories": 1.3, "commitments": 1.3, "past_thread": 1.2, "past_plan": 1.1, "past_weeks": 1.1, "past_conversation": 1.1,
           "person": 1.1, "past_person": 0.95, "place": 1.1, "past_place": 0.95, "ripple": 1.0,
           "diary": 0.9, "said_post": 0.9, "said_reply": 0.7}
HALF_LIFE_DAYS = 60.0

_EMBEDDER = None
_EMBEDDER_MODEL = ""
_EMBEDDER_MISSING = False


def _embed_texts(texts: list[str], *, model_name: str = "", is_query: bool = False) -> list[list[float]] | None:
    """Optional lazy local embeddings via fastembed. Returns None cleanly when unavailable."""
    global _EMBEDDER, _EMBEDDER_MODEL, _EMBEDDER_MISSING
    if not texts or _EMBEDDER_MISSING:
        return None
    target = model_name or "intfloat/multilingual-e5-small"
    try:
        if _EMBEDDER is None or target != _EMBEDDER_MODEL:
            from fastembed import TextEmbedding  # lazy optional dependency
            _EMBEDDER = TextEmbedding(model_name=target)
            _EMBEDDER_MODEL = target
        prefix = ("query: " if is_query else "passage: ") if "e5" in target.lower() else ""
        prepared = [f"{prefix}{t}" for t in texts]
        vectors = []
        for raw in _EMBEDDER.embed(prepared):
            vec = [float(x) for x in raw]
            norm = math.sqrt(sum(x * x for x in vec))
            vectors.append([x / norm for x in vec] if norm > 0 else vec)
        return vectors
    except ImportError:
        _EMBEDDER_MISSING = True
        return None
    except Exception as error:
        print(f"[Memory] Local embeddings unavailable: {type(error).__name__}.")
        return None


def _pack_vec(vec: list[float]) -> bytes:
    norm = math.sqrt(sum(x * x for x in vec))
    normed = [x / norm for x in vec] if norm > 0 else vec
    return array("f", normed).tobytes()


def _cosine(query_vec: list[float], blob: bytes) -> float:
    arr = array("f")
    arr.frombytes(blob)
    if len(arr) != len(query_vec) or not arr:
        return 0.0
    return sum(a * b for a, b in zip(query_vec, arr, strict=True))

_WORDS = re.compile(r"[^\W_]+")
_HANGUL = re.compile(r"[가-힣]{2,}")
_SMALL_WORDS = set(
    ["the", "and", "her", "she", "for", "with", "that", "this", "from", "was", "were", "has", "had", "have", "not", "but", "you", "your", "are", "out", "into", "then", "than", "just", "its", "about", "after", "before", "again", "over", "some", "more", "most", "very", "been", "while", "still", "today", "morning", "afternoon", "evening", "night", "day", "time", "went", "goes", "going", "gets", "got", "did", "does", "what", "when", "where", "who", "whom", "how", "why", "can", "could", "would", "will", "shall", "should", "may", "might", "must", "like", "know", "think", "tell", "really", "yeah", "yes", "okay", "him", "his", "they", "them", "their", "our", "ours", "mine", "too", "also", "there", "here", "now", "all", "any", "one", "lol", "haha", "don", "didn", "doesn", "isn", "wasn", "aren", "won", "ll", "ve", "re"])
_SMALL_PIECES = set(
    ["했다", "했어", "했는", "했던", "하고", "하는", "하다", "하면", "하지", "해서", "해요", "한다", "할까", "합니", "니다", "습니", "입니", "이다", "이야", "에서", "에게", "으로", "까지", "부터", "이랑", "는데", "었다", "았다", "었어", "았어", "어요", "아요", "세요", "네요", "지만", "그리", "리고", "그래", "래서", "근데", "있다", "있어", "있는", "없다", "없어", "같아", "같은", "정말", "진짜", "너무", "오늘", "어제", "내일", "지금", "그냥", "뭐해", "싶다", "싶어", "고싶"])


@dataclass(frozen=True)
class Source:
    """One file and the rows it stands for."""
    name: str
    path: Path
    rows: Callable[[], Iterable[dict]]


def _pieces(text: str) -> list:
    """Korean words as overlapping pairs of syllables, so endings and particles do not hide a word."""
    return [run[i:i + 2] for run in _HANGUL.findall(text) for i in range(len(run) - 1)]


def _match(query) -> str:
    """A full-text query for any of the meaningful words; only letters and digits ever reach the query language."""
    text = str(query or "").lower()
    words = [w for w in _WORDS.findall(_HANGUL.sub(" ", text)) if len(w) >= 3 and w not in _SMALL_WORDS]
    pieces = [p for p in _pieces(text) if p not in _SMALL_PIECES]
    terms = [f'text : "{w}"' for w in dict.fromkeys(words)] + [f'pieces : "{p}"' for p in dict.fromkeys(pieces)]
    return " OR ".join(terms[:60])


def _freshness(date: str, now: dt.datetime) -> float:
    """1 for today, falling towards one half; an unknown date counts as old."""
    try:
        days = max(0, (now.date() - dt.date.fromisoformat(str(date)[:10])).days)
    except ValueError:
        return 0.5
    return 0.5 + 0.5 * 0.5 ** (days / HALF_LIFE_DAYS)


class MemoryIndex:
    def __init__(self, path):
        self.path = Path(path)

    def search_public(self, sources, query, limit=10, *, now=None) -> list:
        return self._search("docs.scope = 'public'", (), sources, query, limit, now)

    def search_private(self, owner, sources, query, limit=10, *, now=None) -> list:
        """Public rows and the private ones of exactly this owner."""
        if not isinstance(owner, str) or not (owner == "operator" or (owner.startswith("private:") and len(owner) > 8)):
            raise ValueError("A private search needs its owner")
        return self._search("(docs.scope = 'public' OR (docs.scope = 'private' AND docs.owner = ?))", (owner,), sources, query, limit, now)

    def _search(self, allowed, allowed_values, sources, query, limit, now) -> list:
        from .config import config
        use_semantic = bool(config.semantic_memory)
        match, sources = _match(query), list(sources)
        if (not match and not use_semantic) or limit <= 0 or not sources:
            return []
        raw_query = str(query or "").strip()
        if not match and not raw_query:
            return []
        with file_lock(self.path):
            for attempt in (1, 2):
                try:
                    with contextlib.closing(self._open()) as db:
                        self._follow(db, sources)
                        src_names = tuple(s.name for s in sources)
                        src_marks = ",".join("?" * len(src_names))
                        lex_rows = []
                        if match:
                            lex_rows = db.execute(
                                "SELECT docs.id, docs.kind, docs.date, docs.scope, docs.key, docs.item, -bm25(words) AS score "
                                "FROM words JOIN docs ON docs.id = words.rowid "
                                f"WHERE words MATCH ? AND {allowed} AND docs.source IN ({src_marks}) "
                                "ORDER BY score DESC LIMIT ?",
                                (match, *allowed_values, *src_names, CANDIDATES)).fetchall()
                        sem_rows = []
                        if use_semantic and raw_query:
                            sem_rows = self._semantic_search(db, allowed, allowed_values, src_names, raw_query, config.semantic_memory_model)
                    break
                except sqlite3.DatabaseError:
                    if attempt == 2:
                        raise
                    self.path.unlink(missing_ok=True)  # only derived data: build it anew, once
        now = now or dt.datetime.now(dt.UTC)
        if not sem_rows:
            found = [{"kind": kind, "date": date, "scope": scope, "key": key, "item": json.loads(item),
                      "score": score * _freshness(date, now) * WEIGHTS.get(kind, 1.0)}
                     for _doc_id, kind, date, scope, key, item, score in lex_rows]
        else:
            meta: dict[int, tuple] = {}
            rrf: dict[int, float] = {}
            for rank, row in enumerate(lex_rows, start=1):
                doc_id = row[0]
                meta[doc_id] = row[1:6]
                rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
            for rank, row in enumerate(sem_rows, start=1):
                doc_id = row[0]
                meta[doc_id] = row[1:6]
                rrf[doc_id] = rrf.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
            found = [{"kind": meta[doc_id][0], "date": meta[doc_id][1], "scope": meta[doc_id][2],
                      "key": meta[doc_id][3], "item": json.loads(meta[doc_id][4]),
                      "score": rrf[doc_id] * _freshness(meta[doc_id][1], now) * WEIGHTS.get(meta[doc_id][0], 1.0)}
                     for doc_id in rrf]
        found.sort(key=lambda r: (r["score"], r["date"]), reverse=True)
        return found[:limit]

    @staticmethod
    def _semantic_search(db, allowed: str, allowed_values: tuple, src_names: tuple, query: str, model_name: str) -> list:
        src_marks = ",".join("?" * len(src_names))
        missing = db.execute(
            "SELECT docs.id, words.text FROM docs JOIN words ON words.rowid = docs.id "
            "LEFT JOIN vecs ON vecs.doc_id = docs.id AND vecs.model = ? "
            f"WHERE vecs.doc_id IS NULL AND docs.source IN ({src_marks}) LIMIT ?",
            (model_name, *src_names, SEMANTIC_BACKFILL_LIMIT)).fetchall()
        if missing:
            embedded = _embed_texts([t for _, t in missing], model_name=model_name, is_query=False)
            if embedded is None:
                return []
            db.execute("BEGIN")
            try:
                for (doc_id, _), vec in zip(missing, embedded, strict=False):
                    db.execute("INSERT OR REPLACE INTO vecs (doc_id, model, vec) VALUES (?, ?, ?)",
                               (doc_id, model_name, _pack_vec(vec)))
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        q_embedded = _embed_texts([query], model_name=model_name, is_query=True)
        if not q_embedded:
            return []
        q_vec = q_embedded[0]
        q_norm = math.sqrt(sum(x * x for x in q_vec))
        if q_norm > 0:
            q_vec = [x / q_norm for x in q_vec]
        rows = db.execute(
            "SELECT docs.id, docs.kind, docs.date, docs.scope, docs.key, docs.item, vecs.vec "
            "FROM docs JOIN vecs ON vecs.doc_id = docs.id "
            f"WHERE vecs.model = ? AND {allowed} AND docs.source IN ({src_marks})",
            (model_name, *allowed_values, *src_names)).fetchall()
        scored = []
        for doc_id, kind, date, scope, key, item, blob in rows:
            sim = _cosine(q_vec, blob)
            if sim >= SEMANTIC_MIN_SCORE:
                scored.append((doc_id, kind, date, scope, key, item, sim))
        scored.sort(key=lambda r: r[6], reverse=True)
        return scored[:CANDIDATES]

    def _open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, isolation_level=None)
        try:
            # Nothing here needs to survive a crash, and no side files are left next to her memories.
            db.execute("PRAGMA journal_mode = MEMORY")
            db.execute("PRAGMA synchronous = OFF")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, VERSION):
                raise sqlite3.DatabaseError("index of another version")
            if version == 0:
                db.executescript(f"""
                    BEGIN;
                    CREATE TABLE files (
                        source TEXT PRIMARY KEY,
                        digest TEXT NOT NULL,
                        mtime_ns INTEGER,
                        size INTEGER,
                        ino INTEGER
                    );
                    CREATE TABLE docs (
                        id INTEGER PRIMARY KEY, source TEXT NOT NULL, kind TEXT NOT NULL,
                        scope TEXT NOT NULL CHECK (scope IN ('public', 'private')), owner TEXT NOT NULL,
                        date TEXT NOT NULL, key TEXT NOT NULL, item TEXT NOT NULL,
                        CHECK ((scope = 'public') = (owner = '')));
                    CREATE INDEX docs_source ON docs (source);
                    CREATE VIRTUAL TABLE words USING fts5 (text, pieces, tokenize = 'porter unicode61');
                    CREATE TABLE vecs (doc_id INTEGER PRIMARY KEY, model TEXT NOT NULL, vec BLOB NOT NULL);
                    PRAGMA user_version = {VERSION};
                    COMMIT;""")
        except BaseException:
            db.close()
            raise
        return db

    @staticmethod
    def _follow(db, sources) -> None:
        """Replace the rows of every file that changed since it was last indexed."""
        for source in sources:
            path = Path(source.path)
            try:
                st = path.stat()
                mtime_ns: int | None = st.st_mtime_ns
                size: int | None = st.st_size
                ino: int | None = st.st_ino
            except OSError:
                mtime_ns = None
                size = None
                ino = None

            known = db.execute(
                "SELECT digest, mtime_ns, size, ino FROM files WHERE source = ?",
                (source.name,),
            ).fetchone()

            if mtime_ns is None:
                if known and known[0] == "" and known[1] is None and known[2] is None:
                    continue
                digest = ""
            else:
                if (
                    known
                    and known[0] != ""
                    and known[1] == mtime_ns
                    and known[2] == size
                    and known[3] == ino
                ):
                    continue
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if known and known[0] == digest:
                    db.execute(
                        "UPDATE files SET mtime_ns = ?, size = ?, ino = ? WHERE source = ?",
                        (mtime_ns, size, ino, source.name),
                    )
                    continue

            rows = list(source.rows()) if digest else []
            for r in rows:
                if r["scope"] not in ("public", "private") or (r["scope"] == "public") != (r["owner"] == ""):
                    raise ValueError("A memory row needs a clear scope")
            from .config import config
            db.execute("BEGIN")
            try:
                db.execute("DELETE FROM vecs WHERE doc_id IN (SELECT id FROM docs WHERE source = ?)", (source.name,))
                db.execute("DELETE FROM words WHERE rowid IN (SELECT id FROM docs WHERE source = ?)", (source.name,))
                db.execute("DELETE FROM docs WHERE source = ?", (source.name,))
                inserted = []
                for r in rows:
                    added = db.execute(
                        "INSERT INTO docs (source, kind, scope, owner, date, key, item) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (source.name, r["kind"], r["scope"], r["owner"], str(r["date"] or "")[:40], r["key"],
                         json.dumps(r["item"], ensure_ascii=False)))
                    db.execute("INSERT INTO words (rowid, text, pieces) VALUES (?, ?, ?)",
                               (added.lastrowid, r["text"], " ".join(_pieces(r["text"]))))
                    inserted.append((added.lastrowid, r["text"]))
                if config.semantic_memory and inserted:
                    embedded = _embed_texts([t for _, t in inserted], model_name=config.semantic_memory_model, is_query=False)
                    if embedded is not None:
                        for (doc_id, _), vec in zip(inserted, embedded, strict=False):
                            db.execute("INSERT OR REPLACE INTO vecs (doc_id, model, vec) VALUES (?, ?, ?)",
                                       (doc_id, config.semantic_memory_model, _pack_vec(vec)))
                db.execute(
                    "INSERT OR REPLACE INTO files (source, digest, mtime_ns, size, ino) VALUES (?, ?, ?, ?, ?)",
                    (source.name, digest, mtime_ns, size, ino),
                )
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise


# --- What goes in ---

def _row(kind, text, item, *, date="", owner="", key=None) -> dict:
    """Public unless it has an owner. ``key`` is the wording that shows whether a prompt already contains it."""
    return {"kind": kind, "scope": "private" if owner else "public", "owner": owner, "date": str(date or ""),
            "text": text, "key": text if key is None else key, "item": item}


def _passages(text) -> list:
    """Long text in pieces of a few sentences, so a search returns the part that fits."""
    out = [""]
    for sentence in re.split(r"(?<=[.!?…\n])\s+", str(text or "").strip()):
        if out[-1] and len(out[-1]) + len(sentence) > PASSAGE:
            out.append("")
        out[-1] = f"{out[-1]} {sentence}".strip()[:PASSAGE * 3]
    return [p for p in out if p]


def _dicts(rows) -> list:
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def life_rows(journal) -> list:
    """Public: threads that are over, earlier days, and what she said about her life."""
    data, rows = journal.load(), []
    for t in _dicts(data.get("old_threads")):
        notes = [str(n) for n in t.get("notes") or []]
        rows.append(_row("past_thread", " ".join([str(t.get("about") or ""), *notes]),
                         {"kind": "past_thread", "about": t.get("about", ""), "notes": notes[-3:], "ended": t.get("over", "")},
                         date=t.get("over") or t.get("since"), key=str(t.get("about") or "")))
    for date, day in (data.get("days") or {}).items():
        what = [str(m["what"]) for m in _dicts(day.get("moments") if isinstance(day, dict) else None) if m.get("what")]
        if what:
            rows.append(_row("past_day", " ".join(what), {"kind": "past_day", "date": date, "moments": what[-4:]}, date=date, key=what[-1]))
    for e in _dicts(data.get("log")):
        if e.get("text"):
            kind = f"said_{e.get('kind', 'post')}"
            rows.append(_row(kind, str(e["text"]), {"kind": kind, "date": e.get("date", ""), "text": str(e["text"])[:200]}, date=e.get("date")))
    for d in journal.public_details().values():
        text = f"{d.get('label')}: {d.get('value')}"
        rows.append(_row("life_detail", text, {"kind": "life_detail", "text": text}, date=d.get("since")))
    return rows


def mind_rows(store) -> list:
    """Chapters, earlier moments and finished plans; what is between the two of them belongs to the operator side."""
    data, rows = store.load(), []
    for name, owner, kind in (("public_chapters", "", "past_weeks"), ("operator_chapters", "operator", "past_weeks_with_him")):
        for c in _dicts(data.get(name)):
            period = str(c.get("period") or "")
            rows += [_row(kind, p, {"kind": kind, "period": period, "text": p}, date=(re.findall(r"\d{4}-\d\d-\d\d", period) or [""])[-1], owner=owner)
                     for p in _passages(c.get("summary"))]
    for e in _dicts(data.get("recent_stream")):
        activity, date = str(e.get("activity") or ""), str(e.get("at") or "")[:10]
        if activity:
            rows.append(_row("past_moment", f"{e.get('location') or ''} {activity}",
                             {"kind": "past_moment", "date": date, "location": e.get("location", ""), "activity": activity},
                             date=date, owner="operator" if e.get("private") else "", key=activity))
    for p in _dicts(data.get("active_plans")):
        if p.get("status") != "completed":
            continue  # open plans are always in view, and what she called off did not happen
        steps = [str(s.get("what") or "") for s in _dicts(p.get("public_steps"))]
        item = {"kind": "past_plan", "date": p.get("end_date", ""), "title": p.get("title", ""), "place": p.get("place", ""), "steps": steps}
        text, public = " ".join([str(p.get("title") or ""), str(p.get("place") or ""), *steps]), p.get("visibility") == "public_ok"
        rows.append(_row("past_plan", text, item, date=p.get("end_date"), owner="" if public else "operator", key=str(p.get("title") or "")))
        if p.get("private_notes"):
            notes = str(p["private_notes"])
            rows.append(_row("past_plan", f"{p.get('title') or ''} {notes}",
                             {"kind": "past_plan", "date": p.get("end_date", ""), "title": p.get("title", ""), "private_notes": notes[:PASSAGE]},
                             date=p.get("end_date"), owner="operator", key=notes))
    # Fictional people, recurring places, and resolved ripples (never toward_her, never unresolved future ripples)
    for list_key, kind in (("people", "person"), ("old_people", "past_person")):
        for p in _dicts(data.get(list_key)):
            name = str(p.get("name") or "").strip()
            if not name:
                continue
            parts = [name, str(p.get("who") or ""), str(p.get("between") or ""), str(p.get("lately") or "")]
            text = " ".join(x for x in parts if x)
            item = {"kind": kind, **{k: p[k] for k in ("name", "who", "between", "lately", "since", "until") if p.get(k)}}
            rows.append(_row(kind, text, item, date=p.get("until") or p.get("since") or "", key=name))
    for list_key, kind in (("places", "place"), ("old_places", "past_place")):
        for pl in _dicts(data.get(list_key)):
            name = str(pl.get("name") or "").strip()
            if not name:
                continue
            parts = [name, str(pl.get("kind") or ""), str(pl.get("lately") or "")]
            text = " ".join(x for x in parts if x)
            item = {"kind": kind, **{k: pl[k] for k in ("name", "kind", "lately", "since", "until") if pl.get(k)}}
            rows.append(_row(kind, text, item, date=pl.get("until") or pl.get("since") or "", key=name))
    for r in _dicts(data.get("ripples")):
        if not r.get("resolved"):
            continue
        seed = str(r.get("seed") or "").strip()
        if not seed:
            continue
        date = str(r.get("resolved_at") or r.get("due_at") or "")[:10]
        rows.append(_row("ripple", " ".join(x for x in (seed, str(r.get("from_event") or "")) if x),
                         {"kind": "ripple", "seed": seed, "date": date}, date=date, key=seed))
    return rows


def conversation_rows(channel) -> list:
    """Operator side: every answered Telegram turn."""
    rows = []
    for r in channel.load()["turns"].values():
        if not isinstance(r, dict) or not r.get("ack_sent"):
            continue
        he, she, date = str(r.get("inbound") or ""), str(r.get("reply") or ""), str(r.get("created_at") or "")[:10]
        if he or she:
            rows.append(_row("past_conversation", f"{he} {she}",
                             {"kind": "past_conversation", "date": date, **({"he_said": he[:PASSAGE]} if he else {}), "you_said": she[:PASSAGE // 2]},
                             date=date, owner="operator", key=he or she))
    return rows


def diary_rows(path) -> list:
    """Operator side: her private reflections."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict):
            rows += [_row("diary", p, {"kind": "diary", "date": e.get("date", ""), "text": p}, date=e.get("date"), owner="operator")
                     for p in _passages(e.get("entry"))]
    return rows


_NOT_CONTENT = {"id", "scope", "subject", "source_ids", "updated_at", "created_at", "status", "confidence", "history"}
CONTINUITY = ("memories", "commitments", "pursuits", "artifacts", "drafts")


def continuity_rows(store) -> list:
    """Everything the continuity store keeps, each item with its own scope. The store decides what may be shown."""
    def words(value):
        if isinstance(value, str):
            return [value]
        if isinstance(value, dict):
            return [w for k, v in value.items() if k not in _NOT_CONTENT for w in words(v)]
        return [w for v in value for w in words(v)] if isinstance(value, list) else []
    data, rows = store.load(), []
    for collection in CONTINUITY:
        for key, item in data[collection].items():
            scope = item.get("scope")
            if scope == "public" or scope == "operator" or str(scope).startswith("private:"):
                rows.append(_row(collection, " ".join(words(item)), [collection, key], date=str(item.get("updated_at") or "")[:10],
                                 owner="" if scope == "public" else scope, key=key))
    return rows


# --- Who asks ---

def _unavailable(error) -> None:
    print(f"[Memory] Search index not used: {type(error).__name__}.")


def _life_source(journal) -> Source:
    return Source("life", journal.path, lambda: life_rows(journal))


def _mind_source(store) -> Source:
    return Source("mind", store.path, lambda: mind_rows(store))


def _bounded(found, shown, limit, max_chars) -> list:
    """The best results that the prompt does not contain yet, within a fixed size."""
    from .public_boundary import public_data
    out, size = [], 2
    for r in found:
        start = r["key"].strip()[:120]
        if start and (start in shown or json.dumps(start, ensure_ascii=False)[1:-1] in shown):
            continue
        item = public_data(r["item"]) if r["scope"] == "public" else r["item"]
        length = len(json.dumps(item, ensure_ascii=False)) + 2
        if size + length > max_chars:
            continue
        out.append(item)
        size += length
        if len(out) >= limit:
            break
    return out


def recall_life(journal, query, limit) -> list | None:
    """Her earlier life from one journal, or None when the index cannot be used."""
    try:
        found = MemoryIndex(journal.path.with_name(FILE_NAME)).search_public([_life_source(journal)], query, limit)
    except Exception as error:  # the files are fine without it; recall falls back to plain word overlap
        _unavailable(error)
        return None
    return [r["item"] for r in found]


def recall_public(query, *, shown="", limit=6, max_chars=2400) -> list:
    """What fits ``query`` from her public life. Safe for anything that may reach Bluesky."""
    from .life import journal
    from .mind_state import mind_store
    her_life = journal()
    try:
        found = MemoryIndex(her_life.path.with_name(FILE_NAME)).search_public([_life_source(her_life), _mind_source(mind_store())], query, CANDIDATES)
    except Exception as error:  # the files are fine without it; recall falls back to plain word overlap
        _unavailable(error)
        found = [{"key": "", "scope": "public", "item": item} for item in her_life._recall_by_words(query, limit)]
    return _bounded(found, shown, limit, max_chars)


def recall_private(query, *, shown="", limit=5, max_chars=1800) -> list:
    """What fits ``query`` from her life and from what she and her operator shared. Private Telegram side only."""
    from .life import journal
    from .mind_state import mind_store
    from .operator_channel import OperatorChannel
    from .vault import vault
    try:
        her_life, channel = journal(), OperatorChannel()
        diary = vault.vault_dir / "private_journal.jsonl"
        sources = [_life_source(her_life), _mind_source(mind_store()), Source("conversation", channel.path, lambda: conversation_rows(channel)),
                   Source("diary", diary, lambda: diary_rows(diary))]
        found = MemoryIndex(her_life.path.with_name(FILE_NAME)).search_private("operator", sources, query, CANDIDATES)
    except Exception as error:  # an extra for her answer; it must never be the reason he gets none
        _unavailable(error)
        return []
    return _bounded(found, shown, limit, max_chars)


def status() -> str:
    """The state of the index in words, for ``/health``. Only looks: nothing is built, repaired or locked."""
    from .life import journal
    path = journal().path.with_name(FILE_NAME)
    if not path.exists():
        return "not built yet"
    try:
        with contextlib.closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            if db.execute("PRAGMA user_version").fetchone()[0] != VERSION:
                return "from another version, is rebuilt on next use"
            rows = db.execute("SELECT count(*) FROM docs").fetchone()[0]
            vec_rows = 0
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='vecs'").fetchone():
                vec_rows = db.execute("SELECT count(*) FROM vecs").fetchone()[0]
    except sqlite3.DatabaseError:
        return "damaged, is rebuilt on next use"
    suffix = ", semantic" if vec_rows > 0 else ""
    return f"ready ({rows} {'entry' if rows == 1 else 'entries'}{suffix})"


def continuity_scores(store, query, scope) -> dict | None:
    """{(collection, id): relevance} for a continuity search, or None when the index cannot be used."""
    index, sources = MemoryIndex(store.path.with_name(FILE_NAME)), [Source("continuity", store.path, lambda: continuity_rows(store))]
    try:
        found = (index.search_public(sources, query, CANDIDATES) if scope == "public"
                 else index.search_private(scope, sources, query, CANDIDATES))
    except Exception as error:  # the files are fine without it; recall falls back to plain word overlap
        _unavailable(error)
        return None
    return {tuple(r["item"]): r["score"] for r in found}
