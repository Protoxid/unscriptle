"""Explicit operator tools. No outbound network requests or social messages. With more than one persona, add which: --persona NAME"""
import argparse
import contextlib
import json
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        with contextlib.suppress(Exception):
            _stream.reconfigure(encoding="utf-8", errors="replace")


def files(args) -> int:
    """How the persona and its keys lie on the disk."""
    from studio.store import MEMORY_KEY, Refused, Store
    store = Store.here()
    try:
        if args.command == "lock-files":
            store.lock()
            print("Locked: the keys are encrypted, and the persona's folders are closed to every other account.")
        elif args.command == "unlock-files":
            print(f"Unlocked: {store.unlock()} files of the persona. The keys and the memory with the private chat stay encrypted.")
        elif args.command == "copy-for-another-computer":
            store.unlocked_copy(args.directory)
            print(f"Written to {args.directory}. Anyone who has this copy can read the keys: delete it after the move.")
        else:
            key = store.env().get(MEMORY_KEY)
            if not key:
                print("There is no memory key yet.")
                return 1
            print(f"{MEMORY_KEY}={key}\nKeep this line in a password manager, and close this window afterwards.")
    except Refused as error:
        print(error)
        return 1
    return 0


def main():
    from agent import places
    places.choose()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("new-life", help="Make the empty encrypted memory of a new persona; refuses when one exists")
    commands.add_parser("lock-files", help="Encrypt the keys for this account, and close the persona's folders to every other one")
    commands.add_parser("unlock-files", help="Make a persona's facts, texts and pictures readable when an older version encrypted them")
    commands.add_parser("show-memory-key", help="Show the only key to the memory, to keep in a password manager")
    moving = commands.add_parser("copy-for-another-computer", help="Write a readable copy of the persona and its keys; delete it after the move")
    moving.add_argument("directory", type=Path)
    commands.add_parser("pending", help="List delivery IDs and reserved costs without private content")
    commands.add_parser("pending-deliveries", help="List pending delivery IDs, endpoints and statuses only (safe for public logs)")
    commands.add_parser("interrupted-orders", help="List interrupted operator orders by number only (safe for public logs)")
    export = commands.add_parser("export-work", help="Export public creative artifacts only")
    export.add_argument("directory", type=Path)
    billing = commands.add_parser("reconcile-cost", help="Apply a cost verified in the provider dashboard")
    billing.add_argument("reservation_id")
    billing.add_argument("actual_cost", type=float)
    billing.add_argument("--evidence", required=True, help="Provider receipt/reference; no secrets")
    resolve = commands.add_parser("resolve-delivery", help="Record a manually verified delivery or abandon an uncertain action")
    resolve.add_argument("action_id")
    resolve.add_argument("--receipt", help="Verified remote URI or message ID")
    resolve.add_argument("--abandon", action="store_true")
    resolve.add_argument("--evidence", required=True)
    commands.add_parser("forget-telegram-chat", help="Clear the words of the finished Telegram chat and the summaries of their weeks; prints counts only")
    commands.add_parser("forget-memories-of-him", help="Clear her private memories, promises and records from their chat; prints counts only")
    since = commands.add_parser("forget-since", help="Forget what happened with him from a moment on (chat words, memories of him, feelings, her moments, diary lines); prints counts only")
    since.add_argument("time", help="ISO time with its zone, e.g. 2026-12-21T15:22:18Z")
    commands.add_parser("reference-status", help="List reference counts and quarantined public source URLs")
    source_review = commands.add_parser("reopen-source", help="Permit fresh retrieval after operator source review")
    source_review.add_argument("url")
    source_review.add_argument("--evidence", required=True, help="Public review reference; no private text or secrets")
    operator = commands.add_parser("resolve-operator", help="Close an interrupted operator command after receipt review; never rerun it")
    operator.add_argument("update_id")
    operator.add_argument("--evidence", required=True, help="Review reference; no secrets")
    args = parser.parse_args()
    if args.command in {"lock-files", "unlock-files", "show-memory-key", "copy-for-another-computer"}:
        return files(args)
    from agent.config import DATA_DIR
    from agent.storage import file_lock, read_json
    from agent.vault import vault
    with file_lock(DATA_DIR / "runtime"), closing(vault):  # no readable copy of the memory stays behind
        if args.command == "new-life":
            from agent.new_life import begin
            from agent.persona import EXISTS
            if not EXISTS:
                parser.error("there is no persona yet; make one with: python studio.py")
            there = begin(vault)
            print(f"Nothing changed: there is a life already ({there})." if there else "Ready. The memory is empty and encrypted.")
            return 1 if there else 0
        if vault.enc_file.exists() and not vault.load_vault():
            return 1
        from agent.budget_manager import budget_manager
        from agent.delivery import Outbox
        outbox = Outbox()
        if args.command == "pending":
            from agent.operator_channel import OperatorChannel
            print(json.dumps({"deliveries": {key: {"endpoint": item["endpoint"], "status": item["status"]}
                  for key, item in outbox.pending().items()}, "reservations": budget_manager.get_active_reservations(),
                  "interrupted_operator_commands":[key for key,row in OperatorChannel().load()["turns"].items() if row.get("stage")=="running"]}, indent=2))
        elif args.command == "pending-deliveries":
            print(json.dumps({
                "deliveries": {
                    key: {"endpoint": item["endpoint"], "status": item["status"]}
                    for key, item in outbox.pending().items()
                }
            }, indent=2))
        elif args.command == "interrupted-orders":
            from agent.operator_channel import OperatorChannel
            print(json.dumps({"interrupted_orders": [key for key, row in OperatorChannel().load()["turns"].items()
                                                     if row.get("stage") == "running"],
                              "unconfirmed_deliveries": len(outbox.pending())}))
        elif args.command == "resolve-operator":
            from agent.operator_channel import OperatorChannel
            try:
                OperatorChannel().resolve(args.update_id, args.evidence)
            except ValueError as error:
                parser.error(str(error))
            print("Interrupted command closed after review. It will not be repeated.")
        elif args.command == "forget-telegram-chat":
            from agent.delivery import Outbox
            from agent.mind_state import MindStateStore
            from agent.operator_channel import OperatorChannel
            # The summaries first: only the chat store pushes the bundle to GitHub, so it has to go last.
            weeks = MindStateStore().forget_operator_chapters()
            scrubbed = Outbox().scrub_telegram_payloads()
            counts = OperatorChannel().forget_conversation()
            print(json.dumps({**{k: v for k, v in counts.items() if k != "kept_unfinished"},
                              "forgotten_weeks_with_him": weeks, "scrubbed_outbox_messages": scrubbed, "kept_unfinished": counts["kept_unfinished"]}))
        elif args.command == "forget-memories-of-him":
            from agent.continuity import ContinuityStore
            from agent.delivery import checkpoint
            gone = ContinuityStore().forget_scope("operator")
            checkpoint()  # this store only saves locally; the bundle has to reach GitHub
            print(json.dumps({"forgotten_memories": gone.pop("memories", 0), "forgotten_promises": gone.pop("commitments", 0),
                              "forgotten_records": gone.pop("events", 0), "forgotten_other": sum(gone.values())}))
        elif args.command == "forget-since":
            from agent import forget
            from agent.context_engine import parse_utc
            from agent.continuity import ContinuityStore
            from agent.delivery import checkpoint
            from agent.mind_state import MindStateStore
            from agent.operator_channel import OperatorChannel
            from agent.state_manager import state_manager
            cutoff = parse_utc(args.time, allow_naive=False)
            if cutoff is None:
                parser.error("time must be ISO with its zone, e.g. 2026-12-21T15:22:18Z")
            from agent.life import journal
            gone = forget.memories(ContinuityStore(), cutoff)
            kept_older = gone.pop("kept_older", 0)
            result = {"forgotten_waiting_messages": forget.waiting(vault.vault_dir / "telegram_inbox.json", cutoff),
                      **forget.diary(vault.vault_dir / "private_journal.jsonl", cutoff),
                      **forget.life(journal(), cutoff),
                      "forgotten_summaries": forget.chapters(MindStateStore(), cutoff),
                      "forgotten_moments": forget.moments(MindStateStore(), cutoff),
                      "forgotten_feelings": forget.feelings(state_manager, cutoff),
                      "forgotten_memories": gone.pop("memories", 0), "forgotten_promises": gone.pop("commitments", 0),
                      "forgotten_records": gone.pop("events", 0), "forgotten_other": sum(gone.values()),
                      "kept_older_memories": kept_older, **forget.chat(OperatorChannel(), cutoff)}
            from agent.delivery import Outbox
            result["scrubbed_outbox_messages"] = Outbox().scrub_telegram_payloads()
            checkpoint()  # one encrypted bundle with all of it, pushed to the state branch where that is on
            print(json.dumps(result))
        elif args.command in {"reference-status", "reopen-source"}:
            from agent.discussion import ReferenceLibrary
            library = ReferenceLibrary()
            if args.command == "reference-status":
                data = library.load()
                print(json.dumps({"sources":len(data["sources"]), "interpretations":len(data["claims"]),
                                  "quarantined_urls":data.get("quarantined_urls",[])}, indent=2))
            else:
                try:
                    library.reopen_source(args.url, args.evidence)
                except ValueError as error:
                    parser.error(str(error))
                print("Source reopened for fresh retrieval. Prior interpretations retired.")
        elif args.command == "export-work":
            from agent.continuity import ContinuityStore
            args.directory.mkdir(parents=True, exist_ok=True)
            count = 0
            for key, item in ContinuityStore().load()["artifacts"].items():
                if item["scope"] != "public":
                    continue
                import hashlib
                filename = hashlib.sha256(key.encode()).hexdigest()[:16] + ".md"
                (args.directory / filename).write_text(
                    f'# {item["title"]}\n\nFictional AI persona creative work. Version {item["version"]}.\n\n'
                    + item["content"] + "\n\nEvidence IDs: " + ", ".join(item["source_ids"]) + "\n", encoding="utf-8")
                count += 1
            print(f"Exported {count} public creative artifacts.")
        elif args.command == "reconcile-cost":
            reservation = budget_manager.get_active_reservations().get(args.reservation_id)
            if not reservation:
                parser.error("Unknown active reservation")
            budget_manager.reconcile(args.reservation_id, args.actual_cost,
                model=reservation.get("model", ""), action_type=reservation.get("action_type", "llm_generation"),
                details="operator verified: " + args.evidence)
        elif args.command == "resolve-delivery":
            if bool(args.receipt) == bool(args.abandon):
                parser.error("Choose exactly one of --receipt and --abandon")
            item = read_json(outbox.path, {}).get(args.action_id)
            if not item or item["status"] not in {"prepared", "uncertain"}:
                parser.error("Unknown or already resolved action")
            receipt = {"uri" if args.receipt and args.receipt.startswith("at://") else "id": args.receipt}
            outbox.update(args.action_id, status="abandoned" if args.abandon else "delivered",
                          receipt=None if args.abandon else receipt, operator_evidence=args.evidence)
            if args.abandon:
                print("Delivery marked abandoned after review. It will not be retried.")
            else:
                print("Delivery marked delivered after receipt review.")
        vault.save_vault()
    return 0


if __name__ == "__main__":
    sys.exit(main())
