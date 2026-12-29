"""The fictional people in her life: hers to choose, and with lives that go on without her. She starts with none."""
import contextlib
import datetime as dt
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent import mind, her_people
from agent.config import config
from agent.mind_state import MindStateStore

NOW = dt.datetime(2026, 12, 22, 12, tzinfo=dt.timezone.utc)
FRIEND = {"id": None, "name": "Mirae", "who": "old school friend", "between": "easy, a bit out of touch", "lately": "looking for a flat"}


def ago(**time):
    return (NOW - dt.timedelta(**time)).isoformat()


class WithStore(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = MindStateStore(Path(folder.name) / "mind_state.json")

    def friend(self):
        self.store.change_people([FRIEND])
        return self.store.people()[0]


class TestWhoSheHas(WithStore):
    def test_she_starts_with_nobody(self):
        self.assertEqual(self.store.people(), [])

    def test_she_meets_changes_and_loses_people(self):
        known = self.friend()
        self.assertEqual((known["name"], known["who"], known["lately"]), ("Mirae", "old school friend", "looking for a flat"))
        self.store.change_people([{"id": known["id"], "between": "close again"}])
        (now,) = self.store.people()
        self.assertEqual((now["who"], now["between"], now["since"]), ("old school friend", "close again", known["since"]))
        self.store.change_people([{"id": known["id"], "gone": True}])
        self.assertEqual(self.store.people(), [])
        self.assertEqual([p["name"] for p in self.store.load()["old_people"]], ["Mirae"])

    def test_the_same_person_is_not_kept_twice_and_nameless_rows_change_nothing(self):
        self.friend()
        self.store.change_people([{"id": None, "name": "mirae", "who": "friend from school"}, {"id": "x", "gone": True}, {"id": None, "who": "someone"},
                                  {"id": None, "name": 5}])
        (only,) = self.store.people()
        self.assertEqual(only["who"], "friend from school")

    def test_being_with_someone_counts_as_contact(self):
        self.friend()
        self.store.met(["Mirae", "the man at the counter"], NOW)
        self.assertEqual(self.store.people()[0]["last_contact"], NOW.isoformat())

    def test_only_people_fit_for_her_public_side_are_kept_and_never_a_real_one(self):
        gen = MagicMock()
        gen.is_public_safe.side_effect = lambda d: "secret" not in str(d)
        rows = [FRIEND, {**FRIEND, "name": "Jun", "between": "a secret"}, {**FRIEND, "name": "@someone.bsky.social"}, {**FRIEND, "name": "Raffaele"},
                {"id": "p1", "gone": True}]
        with patch.object(her_people, "_his_names", return_value={"raffaele"}):
            her_people.keep(rows, self.store, gen)
        self.assertEqual([p["name"] for p in self.store.people()], ["Mirae"])


class TestTheMirror(unittest.TestCase):
    def test_it_says_how_long_she_was_alone_and_at_home(self):
        stream = [{"at": ago(days=6), "activity": "before this was kept"},
                  {"at": ago(days=5), "with": ["Mirae"], "at_home": False},
                  {"at": ago(days=2), "with": [], "at_home": False},
                  {"at": ago(hours=5), "with": [], "at_home": True}]
        self.assertEqual(her_people.lately(stream, NOW), {"alone_for": "5 days", "at_home_for": "2 days"})

    def test_it_only_counts_what_it_knows(self):
        self.assertEqual(her_people.lately([{"at": ago(days=6)}], NOW), {})
        self.assertEqual(her_people.lately([{"at": ago(days=6)}, {"at": ago(hours=7), "with": [], "at_home": True}], NOW),
                         {"alone_for": "at least 7 hours", "at_home_for": "at least 7 hours"})

    def test_company_right_now_is_not_being_alone(self):
        self.assertEqual(her_people.lately([{"at": ago(minutes=20), "with": ["Mirae"], "at_home": False}], NOW), {})


class TestTheirOwnLives(WithStore):
    def play(self, answer, safe=True, roll=None):
        gen = MagicMock()
        gen._call_llm.return_value = (answer if isinstance(answer, str) or answer is None else json.dumps(answer), "m")
        gen.is_public_safe.return_value = safe
        context = MagicMock(date_display="2026-12-22", day_of_week="Tuesday", local_time_display="21:00 KST", season="winter", holiday_note=None)
        with contextlib.redirect_stdout(io.StringIO()), patch.object(her_people, "chance", return_value=roll):
            her_people.meanwhile(context, self.store, gen, NOW)
        return gen

    def test_nobody_means_no_call(self):
        self.play({"news": []})._call_llm.assert_not_called()

    def test_what_happens_to_them_and_what_they_say_reaches_her(self):
        known = self.friend()
        self.play({"news": [{"id": known["id"], "lately": "got the flat, moving in January", "to_her": "GUESS WHO HAS KEYS"},
                            {"id": "nobody", "lately": "x", "to_her": "y"}]})
        (row,) = her_people.shown(self.store, NOW)
        self.assertEqual((row["lately"], row["they_just_said"]), ("got the flat, moving in January", ["GUESS WHO HAS KEYS"]))

    def test_her_answer_goes_back_to_them_and_the_message_is_no_longer_new(self):
        known = self.friend()
        self.play({"news": [{"id": known["id"], "to_her": "are you coming on saturday"}]})
        self.store.change_people([{"id": known["id"], "she_said": "can't, i work"}])
        self.store.heard()
        self.assertNotIn("they_just_said", her_people.shown(self.store, NOW)[0])
        self.store.set_people_moved(NOW - dt.timedelta(hours=9))
        sent = self.play({"news": []})._call_llm.call_args.args[1]
        self.assertIn("are you coming on saturday", sent)
        self.assertIn("can't, i work", sent)

    def test_not_again_within_the_hour(self):
        self.friend()
        self.play({"news": []})
        self.play({"news": []})._call_llm.assert_not_called()

    def test_a_broken_or_unsafe_answer_changes_nothing(self):
        known = self.friend()
        for answer, safe in ((None, True), ("no json", True), ({"news": "x"}, True), ({"news": [{"id": known["id"], "lately": "SECRET"}]}, False)):
            self.store.set_people_moved(NOW - dt.timedelta(hours=9))
            self.play(answer, safe)
            self.assertEqual(self.store.people()[0]["lately"], "looking for a flat")

    def test_the_model_that_plays_them_is_a_setting(self):
        self.friend()
        with patch.object(config, "people_model", "some/model"):
            self.assertEqual(self.play({"news": []})._call_llm.call_args.kwargs["model_override"], "some/model")


class TestRelationships(WithStore):
    """A relationship has a past, and two sides."""
    play = TestTheirOwnLives.play

    def test_how_it_got_here_is_kept_and_she_sees_it(self):
        known = self.friend()
        self.store.change_people([{"id": known["id"], "between": "close again"}])
        self.store.change_people([{"id": known["id"], "between": "close again"}])
        (row,) = her_people.shown(self.store, NOW)
        self.assertEqual((row["between"], [b["between"] for b in row["before"]]), ("close again", ["easy, a bit out of touch"]))
        self.assertTrue(row["before"][0]["until"] and row["since"])

    def test_she_remembers_their_last_times_together(self):
        self.friend()
        self.store.add_stream({"at": ago(days=2), "activity": "noodles with Mirae", "with": ["Mirae"]})
        self.store.add_stream({"at": ago(days=1), "activity": "HIDDEN", "with": ["Mirae"], "private": True})
        self.assertEqual(her_people.shown(self.store, NOW)[0]["last_times_together"], ["noodles with Mirae"])

    def test_how_they_feel_about_her_is_theirs_and_she_never_sees_it(self):
        from agent.generator import generator
        known = self.friend()
        self.play({"news": [{"id": known["id"], "toward_her": "MISSES-HER"}]})
        self.store.set_people_moved(NOW - dt.timedelta(hours=9))
        self.assertIn("MISSES-HER", self.play({"news": []})._call_llm.call_args.args[1])
        with patch("agent.mind_state.mind_store", return_value=self.store):
            seen = json.dumps([her_people.shown(self.store, NOW), her_people.named(self.store), generator._private_life_block([])])
        self.assertNotIn("MISSES-HER", seen)

    def test_the_life_command_lists_them_and_what_happened(self):
        known = self.friend()
        self.store.take_news([{"id": known["id"], "toward_her": "MISSES-HER"}], NOW, "the lift stopped")
        self.store.met(["Mirae"], NOW - dt.timedelta(days=2))
        lines = her_people.lines(self.store, NOW)
        self.assertEqual(lines, ["Mirae (old school friend): easy, a bit out of touch; lately: looking for a flat; last contact 2 days ago",
                                 "happened: the lift stopped (0 hours ago)"])

    def test_someone_the_check_did_not_clear_is_counted_in_the_log_without_a_name(self):
        gen = MagicMock()
        gen.is_public_safe.return_value = False
        out = io.StringIO()
        with patch.object(her_people, "_his_names", return_value=set()), contextlib.redirect_stdout(out):
            her_people.keep([FRIEND], self.store, gen)
        self.assertIn("1 ", out.getvalue())
        self.assertNotIn("Mirae", out.getvalue())


class TestChance(WithStore):
    """Whether something happens to her is rolled, not decided by her or by a model."""
    play = TestTheirOwnLives.play
    ROLL = {"luck": -0.4, "size": 0.1}

    def test_how_often_is_a_setting_and_depends_on_the_time_that_passed(self):
        with patch.object(config, "chance_events_per_day", 2.0), patch("agent.her_people.random.random", return_value=0.3):
            self.assertIsNone(her_people.chance(1))
            rolled = her_people.chance(12)
        self.assertTrue(-1 <= rolled["luck"] <= 1 and 0 <= rolled["size"] <= 1)
        with patch.object(config, "chance_events_per_day", 0.0), patch("agent.her_people.random.random", return_value=0.0):
            self.assertIsNone(her_people.chance(1000))

    def test_it_happens_even_when_she_knows_nobody_and_she_sees_it_as_new_once(self):
        gen = self.play({"news": [], "happened": "the lift stopped between two floors"}, roll=self.ROLL)
        self.assertIn('"luck": -0.4', gen._call_llm.call_args.args[1])
        self.assertEqual(her_people.happenings(self.store, NOW), {"just_happened": ["the lift stopped between two floors"]})
        self.store.heard()
        self.assertEqual(her_people.happenings(self.store, NOW + dt.timedelta(hours=5)),
                         {"happened_lately": [{"what": "the lift stopped between two floors", "ago": "5 hours"}]})

    def test_without_a_roll_nothing_happens_whatever_the_model_says(self):
        self.friend()
        self.play({"news": [], "happened": "a storm"})
        self.assertEqual(her_people.happenings(self.store, NOW), {})

    def test_time_that_was_rolled_for_is_not_rolled_again(self):
        self.play({"news": []})
        self.assertEqual(self.store.load()["people_moved_at"], NOW.isoformat())

    def test_a_private_moment_is_not_shown_to_it_and_an_unsafe_event_does_not_happen(self):
        self.store.set_right_now("HIDDEN-PLACE", "x", "", private=True)
        gen = self.play({"news": [], "happened": "SECRET"}, safe=False, roll=self.ROLL)
        self.assertNotIn("HIDDEN-PLACE", gen._call_llm.call_args.args[1])
        self.assertEqual(her_people.happenings(self.store, NOW), {})

    def test_her_mind_sees_what_happened(self):
        from agent.context_engine import build_environment_context
        self.store.take_news([], dt.datetime.now(dt.timezone.utc), "the lift stopped")
        with patch("agent.mind_state.mind_store", return_value=self.store):
            picture, _ = mind.build_picture(build_environment_context(), self.store.load(), [], {}, {})
        self.assertEqual(picture["just_happened"], ["the lift stopped"])
        self.assertIn("just_happened", mind.SYSTEM)

    def test_chance_knows_the_past_month_and_she_is_shown_only_the_latest(self):
        for day in range(40, 0, -1):
            self.store.take_news([], NOW - dt.timedelta(days=day), f"event {day}")
        self.store.heard()
        gen = self.play({"news": []}, roll=self.ROLL)
        known = json.loads(gen._call_llm.call_args.args[1])["already_happened"]
        self.assertEqual(known[0], {"what": "event 31", "ago": "31 days"})
        self.assertEqual((len(known), known[-1]["what"]), (31, "event 1"))
        lately = her_people.happenings(self.store, NOW)["happened_lately"]
        self.assertEqual([h["what"] for h in lately], [f"event {day}" for day in range(6, 0, -1)])
        self.assertEqual(sum(line.startswith("happened: ") for line in her_people.lines(self.store, NOW)), 6)

    def test_what_happened_long_ago_stays_when_little_happens(self):
        self.store.take_news([], NOW - dt.timedelta(days=90), "the flood")
        self.store.take_news([], NOW, "a new neighbour")
        self.assertEqual([h["what"] for h in self.store.load()["happened"]], ["the flood", "a new neighbour"])

    def test_everything_new_is_shown_even_when_much_happened_at_once(self):
        for n in range(9):
            self.store.take_news([], NOW, f"new {n}")
        self.assertEqual(len(her_people.happenings(self.store, NOW)["just_happened"]), 9)

    def test_a_fresh_start_takes_them_along(self):
        from agent import forget
        known = self.friend()
        self.store.take_news([{"id": known["id"], "to_her": "old"}], NOW - dt.timedelta(days=9), "old thing")
        self.store.take_news([{"id": known["id"], "to_her": "new"}], NOW, "new thing")
        forget.moments(self.store, NOW - dt.timedelta(days=1))
        self.assertEqual([s["text"] for s in self.store.people()[0]["said"]], ["old"])
        self.assertEqual([h["what"] for h in self.store.load()["happened"]], ["old thing"])


class TestInHerLife(WithStore):
    def live(self, **decision):
        from agent.context_engine import build_environment_context
        from agent.generator import generator
        now = {"location": "a noodle place", "activity": "eating with Mirae", "with": ["Mirae"], "at_home": False}
        with patch("agent.mind_state.mind_store", return_value=self.store), patch.object(generator, "is_public_safe", return_value=True), \
             patch("agent.life.journal"), patch("agent.state_manager.state_manager"), patch.object(her_people, "_his_names", return_value=set()):
            mind.live({"right_now": now, **decision}, build_environment_context())

    def test_a_decision_brings_people_into_her_life(self):
        self.live(people=[FRIEND])
        self.assertTrue(self.store.people()[0]["last_contact"])
        self.assertEqual(self.store.load()["right_now"]["with"], ["Mirae"])

    def test_her_mind_sees_her_people_and_the_mirror(self):
        from agent.context_engine import build_environment_context
        self.friend()
        self.store.add_stream({"at": (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=3)).isoformat(), "activity": "x", "with": [], "at_home": True})
        with patch("agent.mind_state.mind_store", return_value=self.store):
            picture, _ = mind.build_picture(build_environment_context(), self.store.load(), [], {}, {})
        self.assertEqual(picture["her_people"][0]["name"], "Mirae")
        self.assertEqual(picture["lately"], {"alone_for": "at least 3 days", "at_home_for": "at least 3 days"})

    def test_the_wakeup_asks_for_them_and_keeps_him_out(self):
        self.assertIn("people:[{id:", mind.FORMAT)
        self.assertIn("thread_notes, hopes, people,", " ".join(mind.HIM.split()))
        self.assertIn("she may have none", " ".join(mind.SYSTEM.split()))

    def test_she_can_talk_about_them_everywhere(self):
        from agent.generator import generator
        self.friend()
        with patch("agent.mind_state.mind_store", return_value=self.store):
            self.assertIn("Mirae", generator._private_life_block([]))
            self.assertEqual(generator._public_mind_moment()["people_in_your_life"][0]["name"], "Mirae")

    def test_their_names_are_not_taken_for_something_private(self):
        from agent import privacy_guard
        self.friend()
        with patch("agent.mind_state.mind_store", return_value=self.store):
            self.assertIn("looking for a flat", privacy_guard._collect(False, False).public)


if __name__ == "__main__":
    unittest.main()
