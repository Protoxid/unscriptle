"""Mixed feelings from real events: fading, blending, privacy of causes, and prompt wiring."""
import datetime as dt
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from agent import emotions
from agent.state_manager import StateManager

NOW = dt.datetime(2026, 12, 15, 3, 0, tzinfo=dt.timezone.utc)


class TestEmotionModel(unittest.TestCase):
    def test_feelings_fade_with_time_and_faint_ones_drop(self):
        state = emotions.feel({}, "angry", 0.8, "he ignored her", "private", NOW)
        later = emotions.faded(state, NOW + dt.timedelta(hours=emotions.HALF_LIFE_HOURS))
        self.assertAlmostEqual(later["angry"]["level"], state["angry"]["level"] / 2, places=2)
        self.assertNotIn("angry", emotions.faded(state, NOW + dt.timedelta(hours=30)))

    def test_feelings_mix_and_have_exactly_the_strength_she_gives_them(self):
        state = emotions.apply_appraisal({}, {"happy": 0.6, "shy": 0.5, "<b>not a feeling at all, really</b>": 1},
                                         "he complimented her", "private", NOW)
        self.assertEqual(set(state), {"happy", "shy"})
        for level in (0.4, 0.9, 0.2):  # no stacking on repeats and no lingering when she says it eased
            state = emotions.feel(state, "happy", level, "x", "private", NOW)
            self.assertEqual(state["happy"]["level"], level)
        self.assertEqual(set(emotions.feel(state, "happy", 0, "it passed", "private", NOW)), {"shy"})

    def test_her_own_feeling_words_fade_and_stay_private_unless_public(self):
        state = emotions.feel({}, "homesick", 0.8, "missed daegu", "private", NOW)
        later = emotions.faded(state, NOW + dt.timedelta(hours=emotions.HALF_LIFE_HOURS))
        self.assertAlmostEqual(later["homesick"]["level"], state["homesick"]["level"] / 2, places=2)
        self.assertNotIn("homesick", emotions.describe(state, "public", now=NOW) or "")
        self.assertIn("homesick", emotions.describe(state, "private", now=NOW))

    def test_strong_feelings_read_as_overwhelming(self):
        state = emotions.apply_appraisal({}, {"terrified": 0.9, "anxious": 0.8}, "he was in an accident", "private", NOW)
        text = emotions.describe(state, "private", now=NOW)
        self.assertIn("overwhelmingly terrified", text)
        self.assertEqual(text.count("he was in an accident"), 1)  # the cause is named once

    def test_public_view_hides_private_causes_and_private_only_feelings(self):
        state = emotions.apply_appraisal({}, {"naughty": 0.7, "shy": 0.5}, "his dirty message", "private", NOW)
        state = emotions.feel(state, "bored", 0.4, "nothing much has happened for hours", "public", NOW)
        public = emotions.describe(state, "public", now=NOW)
        private = emotions.describe(state, "private", now=NOW)
        self.assertNotIn("naughty", public)
        self.assertNotIn("dirty", public)
        self.assertIn("shy", public)
        self.assertIn("nothing much has happened", public)
        self.assertIn("naughty", private)
        self.assertIn("his dirty message", private)
        self.assertNotIn("naughty", emotions.short_mood(state, now=NOW))

    def test_nothing_felt_means_nothing_described(self):
        # No built-in tiredness or energy: only feelings she decided she has.
        self.assertEqual(emotions.describe({}, "public", now=NOW), "")


class TestStrongFeelings(unittest.TestCase):
    def test_no_feeling_is_preset_to_last_longer_than_another(self):
        state = emotions.apply_appraisal({}, {"terrified": 0.8, "heartbroken": 0.8, "homesick": 0.8}, "x", "private", NOW)
        later = emotions.faded(state, NOW + dt.timedelta(hours=3))
        self.assertEqual(len({item["level"] for item in later.values()}), 1)


class TestFeelingsLastAsLongAsSheSays(unittest.TestCase):
    """How long a feeling stays is hers to say; anything that happens can still change or end it."""

    def test_a_feeling_she_says_will_stay_for_days_is_still_there_tomorrow(self):
        state = emotions.feel({}, "hurt", 0.8, "he forgot", "private", NOW, lasts_hours=72)
        self.assertIn("hurt", emotions.faded(state, NOW + dt.timedelta(hours=24)))
        self.assertIn("hurt", emotions.faded(state, NOW + dt.timedelta(hours=70)))
        self.assertNotIn("hurt", emotions.faded(state, NOW + dt.timedelta(hours=74)))

    def test_a_short_one_passes_quickly(self):
        state = emotions.feel({}, "startled", 0.6, "a door slammed", "public", NOW, lasts_hours=0.5)
        self.assertNotIn("startled", emotions.faded(state, NOW + dt.timedelta(hours=1)))

    def test_what_happens_can_end_it_early(self):
        state = emotions.feel({}, "hurt", 0.8, "he forgot", "private", NOW, lasts_hours=168)
        self.assertEqual(emotions.feel(state, "hurt", 0, "he said sorry", "private", NOW), {})

    def test_changing_its_strength_without_a_new_time_keeps_her_pace(self):
        state = emotions.feel({}, "hurt", 0.8, "he forgot", "private", NOW, lasts_hours=72)
        state = emotions.feel(state, "hurt", 0.5, "he said sorry, sort of", "private", NOW + dt.timedelta(hours=1))
        self.assertEqual(state["hurt"]["level"], 0.5)
        self.assertIn("hurt", emotions.faded(state, NOW + dt.timedelta(hours=30)))

    def test_without_a_time_it_fades_as_before_and_old_saved_feelings_still_load(self):
        state = emotions.feel({}, "annoyed", 0.8, "x", "private", NOW)
        saved = {"sad": {"level": 0.8, "cause": "x", "scope": "private", "at": NOW.isoformat()}}
        for feelings, name in ((state, "annoyed"), (saved, "sad")):
            later = emotions.faded(feelings, NOW + dt.timedelta(hours=emotions.HALF_LIFE_HOURS))
            self.assertAlmostEqual(later[name]["level"], 0.4, places=2)

    def test_an_appraisal_can_carry_how_long_each_feeling_stays(self):
        state = emotions.apply_appraisal({}, {"lonely": {"level": 0.6, "lasts_hours": 48}, "amused": 0.3}, "x", "private", NOW)
        later = emotions.faded(state, NOW + dt.timedelta(hours=20))
        self.assertIn("lonely", later)
        self.assertNotIn("amused", later)
        for bad in ("forever", -3, None):  # an unusable time is simply not one
            state = emotions.apply_appraisal({}, {"sad": {"level": 0.8, "lasts_hours": bad}}, "x", "private", NOW)
            self.assertAlmostEqual(emotions.faded(state, NOW + dt.timedelta(hours=4))["sad"]["level"], 0.4, places=2)

    def test_the_time_never_shows_in_what_the_public_side_reads(self):
        state = emotions.feel({}, "proud", 0.7, "my post went up", "public", NOW, lasts_hours=30)
        self.assertNotIn("30", emotions.describe(state, "public", now=NOW))


class TestListForTheOperator(unittest.TestCase):
    """/feelings: all of them with strength and reason, the private ones too, for the operator's own chat alone."""

    def test_it_lists_every_feeling_strongest_first_with_its_reason_and_time(self):
        state = emotions.feel({}, "calm", 0.2, "a quiet morning", "public", NOW)
        state = emotions.feel(state, "clingy", 0.7, "he said goodnight early", "private", NOW)
        later = NOW + dt.timedelta(hours=1)
        lines = emotions.listing(state, now=later).splitlines()
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"^quite clingy \(\d+%\): he said goodnight early, 1 hour ago$")
        self.assertRegex(lines[1], r"^a little calm \(\d+%\): a quiet morning, 1 hour ago$")

    def test_more_than_the_prompts_carry_are_listed_and_faded_ones_are_not(self):
        state = {}
        for name in ("happy", "shy", "proud", "nervous", "curious", "hopeful"):
            state = emotions.feel(state, name, 0.5, "", "private", NOW)
        self.assertEqual(len(emotions.listing(state, now=NOW).splitlines()), 6)
        self.assertIn("nothing in particular", emotions.listing(state, now=NOW + dt.timedelta(days=3)))
        self.assertIn("nothing in particular", emotions.listing({}, now=NOW))

    def test_a_feeling_saved_without_a_reason_or_time_still_shows(self):
        self.assertEqual(emotions.listing({"happy": {"level": 0.5}}, now=NOW), "quite happy (50%)")


class TestEmotionWiring(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.manager = StateManager(state_file=pathlib.Path(self.tmp.name) / "agent_state.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_state_keeps_feelings_and_prompt_line_is_public_safe(self):
        self.manager.record_feelings({"angry": 0.8}, "he called her lazy", scope="private")
        reloaded = StateManager(state_file=self.manager.state_file)
        self.assertIn("angry", reloaded.get_state().emotions)
        line = reloaded.format_prompt_state()
        self.assertIn("angry", line)
        self.assertNotIn("lazy", line)
        self.assertIn("lazy", reloaded.feelings_text("private"))

    def test_private_prompt_carries_feelings_that_never_refuse_him_an_order(self):
        from agent.generator import generator
        self.manager.record_feelings({"shy": 0.6, "happy": 0.5}, "he said she looked cute", scope="private")
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        with patch("agent.state_manager.state_manager", self.manager), \
             patch("agent.continuity.ContinuityStore.context", return_value=""):
            prompt = generator._build_private_system_prompt(ctx)
        self.assertIn("YOUR FEELINGS RIGHT NOW", prompt)
        self.assertIn("he said she looked cute", prompt)
        # Her feelings never become a reason to refuse him an order (operator, 2026-12-21, after briefly trying without).
        self.assertIn("never as a reason to refuse him an order", prompt)
        self.assertIn("mix and shift", prompt)
        self.assertIn("never invent a cause", prompt)

    def test_appraisal_retries_once_and_one_bad_value_does_not_discard_the_rest(self):
        from agent.generator import generator
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        good = json.dumps({"feelings": {"scared he\u2019ll drift off": 0.4, "hurt": "very", "jealous": 0.7}, "because": "her"})
        with patch.object(generator, "_call_operator_llm", side_effect=[("not json", "m"), (good, "m")]) as call, \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch("agent.continuity.ContinuityStore.context", return_value=""):
            feelings, _ = generator.appraise_operator_message("i met someone", ctx)
        self.assertEqual(call.call_count, 2)
        self.assertEqual(feelings, {"scared he'll drift off": 0.4, "jealous": 0.7})

    def test_appraisal_accepts_feelings_in_her_own_words(self):
        from agent.generator import generator
        raw = json.dumps({"feelings": {"irritated": 0.6, "Smug ": 0.9, "{bad}": 0.5}, "because": "he was short with me"})
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        with patch.object(generator, "_call_operator_llm", return_value=(raw, "m")), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch("agent.continuity.ContinuityStore.context", return_value=""):
            feelings, cause = generator.appraise_operator_message("whatever. just do it", ctx)
        self.assertEqual(feelings, {"irritated": 0.6, "smug": 0.9})
        self.assertEqual(cause, "he was short with me")
        with patch.object(generator, "_call_operator_llm", return_value=(None, "failed")), \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch("agent.continuity.ContinuityStore.context", return_value=""):
            self.assertEqual(generator.appraise_operator_message("hi", ctx), ({}, ""))

    def test_she_may_say_how_long_a_feeling_about_him_will_stay(self):
        from agent.generator import generator
        raw = json.dumps({"feelings": {"hurt": 0.7, "relieved": 0.4}, "lasts_hours": {"hurt": 96, "nope": 5}, "because": "x"})
        ctx = type("Ctx", (), {"to_prompt_context": lambda self: "CTX"})()
        with patch.object(generator, "_call_operator_llm", return_value=(raw, "m")) as call, \
             patch("agent.operator_channel.OperatorChannel.history", return_value=[]), \
             patch("agent.continuity.ContinuityStore.context", return_value=""):
            feelings, _ = generator.appraise_operator_message("sorry about yesterday", ctx)
        self.assertEqual(feelings, {"hurt": {"level": 0.7, "lasts_hours": 96.0}, "relieved": 0.4})
        self.assertEqual(call.call_args.kwargs["temperature"], 0.4)
        task = call.call_args.args[0].split("TASK:")[-1]
        self.assertIn("if nothing changes it", task)

    def test_inbox_appraises_only_in_live_runs(self):
        from agent.notifier import OperatorNotifier
        with patch("agent.generator.generator.appraise_operator_message", return_value=({"happy": 0.5}, "x")) as appraise, \
             patch("agent.runtime.may_publish", return_value=True), \
             patch("agent.state_manager.state_manager", self.manager):
            OperatorNotifier._feel_about_message("hi", None, is_dry=True)
            appraise.assert_not_called()
            OperatorNotifier._feel_about_message("hi", None, is_dry=False)
            appraise.assert_called_once()
        self.assertIn("happy", self.manager.get_state().emotions)

    def test_nuanced_emotions_decay_and_stay_public_safe(self):
        now = dt.datetime(2026, 12, 15, 3, 0, tzinfo=dt.timezone.utc)
        for name in ("warm", "amused", "relieved", "restless", "wistful", "grateful"):
            self.assertIn(name, emotions.EMOTIONS)
        state = emotions.apply_appraisal(
            {},
            {"warm": 0.75, "wistful": 0.5, "naughty": 0.8},
            "his sweet late night message",
            "private",
            now,
        )
        public = emotions.describe(state, "public", now=now)
        self.assertIn("warm", public)
        self.assertIn("wistful", public)
        self.assertNotIn("naughty", public)
        self.assertNotIn("sweet late night", public)
        later = emotions.faded(state, now + dt.timedelta(hours=emotions.HALF_LIFE_HOURS))
        self.assertAlmostEqual(later["warm"]["level"], state["warm"]["level"] / 2, places=2)

    def test_private_feelings_reach_her_decision_without_their_causes(self):
        from agent import mind
        from agent.context_engine import build_environment_context
        self.manager.record_feelings({"warm": 0.75, "happy": 0.6, "naughty": 0.8}, "his sweet late night message", scope="private")
        with patch("agent.state_manager.state_manager", self.manager):
            picture, _ = mind.build_picture(build_environment_context(), {}, [], {}, {})
        for text in (self.manager.format_prompt_state(), picture["you"]["feelings"]):
            self.assertIn("warm", text)
            self.assertIn("happy", text)
        for hidden in ("sweet late night", "naughty"):
            self.assertNotIn(hidden, self.manager.format_prompt_state())
            self.assertNotIn(hidden, json.dumps(picture, ensure_ascii=False))

    def test_expanded_single_word_feelings_carry_to_public_without_private_only_or_custom(self):
        state = emotions.apply_appraisal(
            {},
            {"submissive": 0.9, "flustered": 0.85, "aroused": 0.8, "touched": 0.75},
            "PRIVATE-REASON",
            "private",
            NOW,
        )
        public = emotions.describe(state, "public", now=NOW)
        self.assertIn("flustered", public)
        self.assertIn("touched", public)
        for hidden in ("submissive", "aroused", "PRIVATE-REASON"):
            self.assertNotIn(hidden, public)
        custom = emotions.feel({}, "homesick", 0.7, "missed daegu", "private", NOW)
        self.assertNotIn("homesick", emotions.describe(custom, "public", now=NOW) or "")

    def test_describe_public_filters_private_only_before_top_slice(self):
        state = {}
        for name, level in (("naughty", 0.95), ("aroused", 0.92), ("submissive", 0.9), ("devoted", 0.88)):
            state = emotions.feel(state, name, level, "PRIVATE-CAUSE", "private", NOW)
        state = emotions.feel(state, "curious", 0.5, "rain on the glass", "public", NOW)
        public = emotions.describe(state, "public", now=NOW)
        self.assertIn("curious", public)
        self.assertIn("rain on the glass", public)
        for hidden in ("naughty", "aroused", "submissive", "devoted", "PRIVATE-CAUSE"):
            self.assertNotIn(hidden, public)

    def test_public_system_prompt_uses_fresh_feelings_and_strips_stale_mood(self):
        import dataclasses
        from agent.context_engine import build_environment_context
        from agent.generator import ContentGenerator

        gen = ContentGenerator()
        ctx = dataclasses.replace(
            build_environment_context(),
            internal_state_desc="- Current mindset: STALE even, nothing in particular.",
        )
        with patch("agent.state_manager.state_manager", self.manager), \
             patch("agent.continuity.ContinuityStore.context", return_value=""):
            empty_prompt = gen._build_system_prompt(ctx)
        self.assertNotIn("STALE", empty_prompt)
        self.assertNotIn("even, nothing in particular", empty_prompt)
        self.assertNotIn("How you feel right now", empty_prompt)

        self.manager.record_feelings({"amused": 0.7}, "a stubborn pigeon", scope="public")
        self.manager.record_feelings({"warm": 0.8}, "PRIVATE-TEXT", scope="private")
        with patch("agent.state_manager.state_manager", self.manager), \
             patch("agent.continuity.ContinuityStore.context", return_value=""):
            fresh_prompt = gen._build_system_prompt(ctx)
        self.assertNotIn("STALE", fresh_prompt)
        self.assertNotIn("PRIVATE-TEXT", fresh_prompt)
        self.assertIn("amused", fresh_prompt)
        self.assertIn("a stubborn pigeon", fresh_prompt)
        self.assertIn("warm", fresh_prompt)

    def test_mind_live_preserves_safe_public_feeling_when_wants_to_say_is_unsafe(self):
        from agent import mind
        from agent.context_engine import build_environment_context
        from agent.mind_state import MindStateStore
        from agent.generator import generator
        from agent.life import LifeJournal

        root = pathlib.Path(self.tmp.name)
        store = MindStateStore(root / "mind_state.json")
        life_journal = LifeJournal(root / "life.json")
        ctx = build_environment_context()
        decision = {
            "right_now": {"location": "cafe", "activity": "reading"},
            "feelings": [
                {"feeling": "wistful", "level": 0.6, "because": "autumn light", "about": "world"},
                {"feeling": "warm", "level": 0.7, "because": "PRIVATE-NOTE", "about": "him"},
            ],
            "actions": [{"kind": "POST", "impulse": "PRIVATE-DRAFT"}],
        }

        def _fake_safe(payload):
            if "feeling" in payload and "PRIVATE" not in json.dumps(payload):
                return True
            return False

        with patch("agent.mind_state.mind_store", return_value=store), \
             patch("agent.life.journal", return_value=life_journal), \
             patch("agent.state_manager.state_manager", self.manager), \
             patch.object(generator, "is_public_safe", side_effect=_fake_safe):
            moment_safe = mind.live(decision, ctx)

        self.assertFalse(moment_safe)
        self.assertIn("wistful", self.manager.feelings_text("public"))
        self.assertIn("autumn light", self.manager.feelings_text("public"))
        self.assertNotIn("PRIVATE-NOTE", self.manager.feelings_text("public"))
        self.assertIn("PRIVATE-NOTE", self.manager.feelings_text("private"))


    def test_korean_feeling_names_are_accepted_and_respect_scope(self):
        self.assertEqual(emotions.feeling_name("설렘"), "설렘")
        self.assertEqual(emotions.feeling_name("조금 답답함"), "조금 답답함")
        now = dt.datetime(2026, 12, 18, 12, 0, tzinfo=dt.timezone.utc)
        bag = emotions.apply_appraisal({}, {"설렘": 0.7}, cause="rainy walk", scope="public", now=now)
        bag = emotions.apply_appraisal(bag, {"서운함": 0.8}, cause="quiet chat", scope="private", now=now)
        pub = emotions.describe(bag, scope="public", now=now)
        priv = emotions.describe(bag, scope="private", now=now)
        self.assertIn("설렘", pub)
        self.assertNotIn("서운함", pub)
        self.assertIn("서운함", priv)


if __name__ == "__main__":
    unittest.main()
