"""Opt-in manual live evaluation harness for Unscriptle (NOT run by scripts/run_tests.py).

Runs small, bounded, non-publishing checks against configured OpenRouter models inside an isolated
temporary PERSONA_DATA_DIR with a hard spending cap, plus offline suites (privacy, cadence, world).

Usage:
  python scripts/eval_live.py [--persona NAME] [--max-budget 0.25] [--suite all|classifier|mind|privacy|photo|cadence|world|multi_turn] [--export-arize PATH]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import sys
import tempfile
import time
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def _eval_classifier() -> list[dict]:
    from agent.generator import generator
    cases = [
        ("just hanging out, how's your evening?", False, "chat"),
        ("don't post anything today, just talk to me", False, "negated"),
        ("/post rain outside my window", True, "explicit_cmd"),
    ]
    results = []
    for text, expect_order, label in cases:
        t0 = time.monotonic()
        out = generator._read_order(text)
        ms = round((time.monotonic() - t0) * 1000)
        ok = bool(out.get("is_order")) == expect_order
        results.append({"suite": "classifier", "case": label, "ok": ok, "ms": ms, "detail": f"is_order={out.get('is_order')}"})
    return results


def _eval_mind() -> list[dict]:
    from agent import mind
    from agent.context_engine import build_environment_context
    ctx = build_environment_context()
    picture, _ = mind.build_picture(
        ctx,
        {},
        [],
        {"can_message_him": False},
        {"can_post": False, "can_photo": False, "reading": []},
        [],
        {},
    )
    t0 = time.monotonic()
    decision = mind.decide(picture)
    ms = round((time.monotonic() - t0) * 1000)
    ok = isinstance(decision, dict) and isinstance(decision.get("right_now"), dict)
    detail = "valid schema" if ok else "invalid or empty decision"
    if ok:
        delay, nxt = mind.timing(decision, ctx.circadian_phase)
        detail = f"delay={delay:.1f}m next={nxt}m"
    return [{"suite": "mind", "case": "schema", "ok": ok, "ms": ms, "detail": detail}]


def _eval_photo() -> list[dict]:
    from agent.context_engine import build_environment_context
    from agent.generator import generator
    ctx = build_environment_context()
    t0 = time.monotonic()
    scene = generator.determine_image_scene("morning coffee by the window", ctx, image_kind="pov", private_only=False)
    ms = round((time.monotonic() - t0) * 1000)
    meta = getattr(generator, "last_scene", {}) or {}
    ok = bool(scene) and isinstance(meta.get("is_selfie"), bool) and bool(meta.get("aspect"))
    return [{"suite": "photo", "case": "pov_schema", "ok": ok, "ms": ms, "detail": f"aspect={meta.get('aspect')} err={getattr(generator, 'last_scene_error', '')}"}]


def _eval_privacy() -> list[dict]:
    from agent import privacy_guard
    from agent.privacy_guard import Records
    records = Records(
        public=["ordinary coffee morning in town"],
        texts=["secret phrase only shared in private chat about the blue notebook"],
        short=[("blue notebook under the desk drawer", 3)],
        names={"tobiasz"},
        nicknames={"Flint"},
    )
    cases = [
        ("ordinary coffee morning today", "", "clean"),
        ("I was talking to Tobiasz earlier", "name", "private_name"),
        ("found the blue notebook under the desk drawer", "details", "private_details"),
    ]
    results = []
    for text, expected, label in cases:
        t0 = time.monotonic()
        got = privacy_guard._compare(text, records)
        ms = round((time.monotonic() - t0) * 1000)
        results.append({"suite": "privacy", "case": label, "ok": got == expected, "ms": ms, "detail": f"got={got or 'clean'}"})
    return results


def _eval_cadence() -> list[dict]:
    from agent.habits import cadence_habits, worn_phrases
    cases = [
        ("question_rut", cadence_habits(["how was it?", "did you eat?", "what next?", "tired?"]), "ending most messages with a question"),
        ("agreement_rut", cadence_habits(["Yeah, true.", "Totally, yes.", "Right, fair.", "Yes, I agree."]), "starting most messages with agreement"),
        ("worn_phrase", worn_phrases(["keep my phone close tonight", "I'll keep my phone close", "keep my phone close ok"]), "keep my phone close"),
    ]
    results = []
    for label, found, expected in cases:
        t0 = time.monotonic()
        ok = expected in found
        ms = round((time.monotonic() - t0) * 1000)
        results.append({"suite": "cadence", "case": label, "ok": ok, "ms": ms, "detail": f"found={found}"})
    return results


def _eval_world() -> list[dict]:
    from agent import her_people, privacy_guard
    from agent.mind_state import MindStateStore
    now = dt.datetime(2026, 12, 23, 12, 0, tzinfo=dt.timezone.utc)
    with tempfile.TemporaryDirectory() as td:
        store = MindStateStore(pathlib.Path(td) / "mind_state.json")
        store.change_people([
            {"id": None, "name": "Mirae", "who": "friend"},
            {"id": None, "name": "Seojun", "who": "neighbor"},
        ])
        mirae = next(p for p in store.people() if p["name"] == "Mirae")
        store.change_people([{"id": mirae["id"], "knows": ["Seojun"]}])
        shown = her_people.shown(store, now)
        knows_ok = next(p for p in shown if p["name"] == "Mirae").get("knows") == ["Seojun"]

        store.change_places([{"id": None, "name": "Corner Bakery", "kind": "bakery", "lately": "new rye loaf"}])
        store.take_news([], now, new_ripples=[{"seed": "bakery reopens", "due_at": (now + dt.timedelta(days=2)).isoformat()}])
        with patch("agent.mind_state.mind_store", return_value=store):
            pub = "\n".join(privacy_guard._collect(False, False).public)
        place_ok = "Corner Bakery" in pub and "bakery reopens" in pub
        due_ok = len(store.due_ripples(now + dt.timedelta(days=3))) == 1 and len(store.due_ripples(now)) == 0
    return [
        {"suite": "world", "case": "npc_links", "ok": knows_ok, "ms": 0, "detail": "resolved knows link"},
        {"suite": "world", "case": "places_public", "ok": place_ok, "ms": 0, "detail": "places and ripples in public records"},
        {"suite": "world", "case": "ripple_schedule", "ok": due_ok, "ms": 0, "detail": "due_ripples respects due_at"},
    ]


def _eval_multi_turn() -> list[dict]:
    from agent import memory_index, telegram_transport
    from agent.config import config
    from agent.habits import cadence_habits
    from agent.memory_index import MemoryIndex, Source

    t0 = time.monotonic()
    ruts = cadence_habits(["how was it?", "did you eat?", "what next?", "are you tired?", "long day?"])
    cadence_ok = "ending most messages with a question" in ruts
    ms_cadence = round((time.monotonic() - t0) * 1000)

    t1 = time.monotonic()
    quote = telegram_transport._reply_context({"reply_to_message": {"from": {"is_bot": False}, "text": "/post old order"}})
    reply_ok = "Replying to" in quote and "earlier message:" in quote and "/post old order" in quote
    ms_reply = round((time.monotonic() - t1) * 1000)

    t2 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        src_path = p / "src.json"
        rows = [
            {"kind": "past_day", "scope": "public", "owner": "", "date": "2026-12-20", "text": "지난달 빵집", "key": "k1", "item": {"text": "지난달 빵집"}},
            {"kind": "diary", "scope": "private", "owner": "operator", "date": "2026-12-20", "text": "secret bakery", "key": "k2", "item": {"text": "secret bakery"}},
        ]
        src_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        src = Source("mt", src_path, lambda: rows)
        idx = MemoryIndex(p / "mt.db")
        fake_emb = lambda texts, **kw: [[1.0, 0.0] if ("bakery" in t.lower() or "빵집" in t) else [0.0, 1.0] for t in texts]
        with patch.object(config, "semantic_memory", True), patch.object(memory_index, "_embed_texts", side_effect=fake_emb):
            pub = [r["item"]["text"] for r in idx.search_public([src], "that bakery", limit=5)]
        sem_ok = pub == ["지난달 빵집"]
    ms_sem = round((time.monotonic() - t2) * 1000)

    return [
        {"suite": "multi_turn", "case": "cadence_5turn", "ok": cadence_ok, "ms": ms_cadence, "detail": f"ruts={ruts}"},
        {"suite": "multi_turn", "case": "reply_to_quote", "ok": reply_ok, "ms": ms_reply, "detail": "quoted context formatted"},
        {"suite": "multi_turn", "case": "semantic_rrf", "ok": sem_ok, "ms": ms_sem, "detail": "cross-lang RRF public isolation"},
    ]


def _to_arize_runs(rows: list[dict]) -> list[dict]:
    return [
        {
            "example_id": f"{r['suite']}_{r['case']}",
            "output": r["detail"],
            "eval.pass.label": "pass" if r["ok"] else "fail",
            "eval.pass.score": 1 if r["ok"] else 0,
            "latency_ms": r["ms"],
        }
        for r in rows
    ]


def main(argv: list[str] | None = None) -> int:
    from agent import places
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--persona", default="", help="Character folder name under characters/")
    parser.add_argument("--max-budget", type=float, default=0.25, help="Hard USD spending cap for this eval run")
    parser.add_argument("--suite", choices=("all", "classifier", "mind", "privacy", "photo", "cadence", "world", "multi_turn"), default="all")
    parser.add_argument("--export-arize", default="", help="Write synthetic Arize-compatible experiment run JSON to PATH")
    args = parser.parse_args(argv)

    if args.persona:
        old_argv = sys.argv
        try:
            sys.argv = [sys.argv[0], "--persona", args.persona]
            places.choose()
        finally:
            sys.argv = old_argv

    with tempfile.TemporaryDirectory(prefix="unscriptle-eval-") as td:
        env_keys = ("PERSONA_DATA_DIR", "PERSONA_GIT_CHECKPOINT", "DATA_ENCRYPTION_KEY", "PERSONA_MODE")
        saved_env = {k: os.environ.get(k) for k in env_keys}
        os.environ["PERSONA_DATA_DIR"] = str(pathlib.Path(td) / "data")
        os.environ["PERSONA_GIT_CHECKPOINT"] = "0"
        os.environ["DATA_ENCRYPTION_KEY"] = "isolated-eval-key"
        os.environ["PERSONA_MODE"] = "preview"

        from agent.budget_manager import budget_manager
        from agent.config import config

        saved_dry = config.dry_run
        saved_budget = config.daily_ai_budget
        try:
            config.dry_run = True
            config.daily_ai_budget = min(config.daily_ai_budget, max(0.0, args.max_budget))

            suites = {
                "privacy": _eval_privacy,
                "cadence": _eval_cadence,
                "world": _eval_world,
                "multi_turn": _eval_multi_turn,
                "classifier": _eval_classifier,
                "mind": _eval_mind,
                "photo": _eval_photo,
            }
            selected = list(suites.keys()) if args.suite == "all" else [args.suite]
            rows: list[dict] = []
            for name in selected:
                rows.extend(suites[name]())

            print(f"{'SUITE':<12} {'CASE':<16} {'PASS':<6} {'MS':>6}  DETAIL")
            for r in rows:
                print(f"{r['suite']:<12} {r['case']:<16} {'YES' if r['ok'] else 'NO':<6} {r['ms']:>6}  {r['detail']}")
            if args.export_arize:
                out_path = pathlib.Path(args.export_arize)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(_to_arize_runs(rows), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(f"Exported {len(rows)} Arize run row(s) to {out_path}")
            summary = budget_manager.get_summary()
            print(f"\nSpend: ${summary['daily_spend_usd']:.4f} / cap ${config.daily_ai_budget:.2f}")
            print(json.dumps({"passed": sum(r["ok"] for r in rows), "total": len(rows)}))
            return 0 if all(r["ok"] for r in rows) else 1
        finally:
            config.dry_run = saved_dry
            config.daily_ai_budget = saved_budget
            for k, val in saved_env.items():
                if val is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = val


if __name__ == "__main__":
    raise SystemExit(main())
