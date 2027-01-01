"""His orders from Telegram: posts, photos, replies, likes, plans and consolidation."""
from __future__ import annotations

from typing import Any, Dict, Optional

from .config import config
from .persona import PERSONA, worded
from .telegram_transport import _failure_reason


class TelegramOrders:
    """What he asks her to do, one method per kind of order."""

    def _tell_not_done(self, context, what: str, reason: str, dry_run) -> None:
        """He asked for it, so he hears that it did not happen, and why as far as that is known."""
        fact = f"{what} was not published: {reason}."
        self.report_to_operator(context, worded(f"What he asked for did not happen. ⟦{fact}⟧"), fact, dry_run=dry_run)

    @staticmethod
    def _why_unpublished(client) -> str:
        held = getattr(client, "held_back", "")
        return (worded("it contained something from her private records, so it was held back") if isinstance(held, str) and held
                else "it was not confirmed by Bluesky")

    def execute_operator_directive(
        self,
        directive: Dict[str, Any],
        context: Any,
        dry_run: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Executes an explicit order from my human on Bluesky.
        Maintains strict space-time and environmental coherence with her current moment.
        Sends a follow-up confirmation message to my human upon completion.
        """
        from .runtime import may_publish
        is_dry = (dry_run if dry_run is not None else config.dry_run) or not may_publish()
        action_type = directive.get("action_type")
        topic_hint = directive.get("topic_hint") or ""
        result: Dict[str, Any] = {"action_type": action_type, "success": False}

        from .operator_channel import BLUESKY_ACTIONS
        if action_type in BLUESKY_ACTIONS and not config.uses_bluesky:  # an order kept from when there was one
            self._tell_not_done(context, "It", "there is no Bluesky account", dry_run)
            return result

        if action_type == "SEND_PRIVATE_PHOTO":
            return self._directive_private_photo(directive, context, is_dry, dry_run, topic_hint, result)
        if action_type == "PLAN_LIFE":
            return self._directive_plan_life(directive, context, is_dry, dry_run, topic_hint, result)
        if action_type == "CANCEL_PLAN":
            return self._directive_cancel_plan(directive, context, is_dry, dry_run, topic_hint, result)
        if action_type == "LOOK_UP":
            return self._directive_look_up(context, is_dry, dry_run, topic_hint, result)
        if action_type == "PUBLISH_FANVUE_POST":
            return self._directive_fanvue_post(directive, context, is_dry, dry_run, topic_hint, result)

        from .bsky_client import bsky_client

        # Ensure Bluesky client has session configured
        bsky_client.dry_run = is_dry
        bsky_client.ensure_session()

        if action_type == "PUBLISH_IMAGE_POST":
            return self._directive_image_post(directive, context, is_dry, dry_run, topic_hint, result)
        if action_type == "PUBLISH_TEXT_POST":
            return self._directive_text_post(directive, context, is_dry, dry_run, topic_hint, result)
        if action_type == "ANSWER_DM":
            return self._directive_answer_dm(directive, context, is_dry, dry_run, topic_hint, result)
        if action_type in ("BROWSE_AND_REPLY", "REPLY_COMMENT", "ANSWER_MENTION"):
            return self._directive_reply(directive, context, is_dry, dry_run, topic_hint, result)
        if action_type == "BROWSE_AND_LIKE":
            return self._directive_like(directive, context, is_dry, dry_run, topic_hint, result)
        if action_type == "CONSOLIDATE":
            return self._directive_consolidate(directive, context, is_dry, dry_run, topic_hint, result)
        if action_type == "DO_ON_BLUESKY":
            if is_dry:
                print(worded("[DRY-RUN] Would do on Bluesky what he asked for."))
                return {**result, "success": True}
            from .bluesky_orders import carry_out_order
            return carry_out_order(self, topic_hint, context, dry_run)
        return result

    def _directive_look_up(self, context: Any, is_dry: bool, dry_run: Optional[bool], request: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Search the web for what he asked and tell him what the pages say. Never touches Bluesky or her public sources."""
        if is_dry:
            print(worded("[DRY-RUN] Would look up what he asked for."))
            return {**result, "success": True}
        from .generator import generator
        from .reading import look_up
        with self.typing(is_dry):
            looked, found = look_up(generator.what_to_look_up(request))
            answer = generator.tell_what_she_found(request, found, context) if found else ""
        if found and not answer:
            answer = "This is what came up:\n" + "\n".join(f"{s['title'] or 'page'}: {s['url']}" for s in found[:5])
        if not answer:
            # His next message can settle it, like any other question she asks him.
            self.send_telegram_bubbles("Nothing usable came up for that. Tell me more precisely what to look for?", dry_run=dry_run)
            return {**result, "needs_answer": True}
        sent = self.send_telegram_bubbles(answer, dry_run=dry_run)
        return {**result, "success": bool(sent), "did": ["looked up: " + q for q in looked], **({"told": answer[:800]} if sent else {})}

    def _directive_fanvue_post(self, directive: Dict[str, Any], context: Any, is_dry: bool, dry_run: Optional[bool],
                               topic_hint: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Operator order to post from the local Fanvue photo queue without touching Bluesky."""
        if not config.uses_fanvue:
            self._tell_not_done(context, "The Fanvue post", "Fanvue is not enabled", dry_run)
            return result
        from .fanvue_queue import choose_photo_for_order, mind_snapshot, publish_chosen_post
        from .generator import generator

        snap = mind_snapshot(limit=20)
        if snap.get("pending_uncertain"):
            self._tell_not_done(
                context,
                "The Fanvue post",
                "an earlier Fanvue upload had an uncertain outcome and needs to be checked first",
                dry_run,
            )
            return result
        upcoming = snap.get("upcoming_photos") or []
        if not upcoming:
            self._tell_not_done(context, "The Fanvue post", "the Fanvue photo queue is empty", dry_run)
            return result

        choice = choose_photo_for_order(upcoming, topic_hint, context, gen=generator)
        res = publish_chosen_post(
            context,
            filename=choice.get("file"),
            audience=choice.get("audience"),
            price_cents=choice.get("price"),
            impulse=topic_hint,
            dry_run=is_dry,
        )
        status = res.get("status")
        if is_dry and status == "dry_run":
            print(f"[DRY-RUN] Would publish Fanvue post {res.get('file')} (audience={res.get('audience')}).")
            return {**result, "success": True, "file": res.get("file"), "audience": res.get("audience")}
        if status == "posted":
            result.update({
                "success": True,
                "file": res.get("file"),
                "post_uuid": res.get("post_uuid", ""),
                "caption": res.get("caption", ""),
                "remaining": res.get("remaining", 0),
            })
            self.report_to_operator(
                context,
                f"The ordered post is published on Fanvue ({res.get('file')}, {res.get('remaining', 0)} queued photos left). Caption: {res.get('caption', '')}",
                f"done. posted to fanvue ({res.get('remaining', 0)} queued photos left).",
                dry_run=dry_run,
            )
            return result

        reasons = {
            "upload_failed": "uploading the photo to Fanvue failed",
            "post_failed": "Fanvue rejected the post",
            "post_uncertain": "the Fanvue post outcome was uncertain so it will not be retried automatically",
            "caption_unavailable": "its caption could not be written",
            "held_back": worded("its caption contained something from her private records"),
            "empty_queue": "the Fanvue photo queue is empty",
            "pending_uncertain": "an earlier Fanvue upload had an uncertain outcome and needs to be checked first",
        }
        self._tell_not_done(context, "The Fanvue post", reasons.get(status, f"status was {status}"), dry_run)
        return result

    def _directive_image_post(self, directive: Dict[str, Any], context: Any, is_dry: bool, dry_run: Optional[bool],
                topic_hint: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Operator image order: draft, scene, budgeted generation, pixel review, publish, confirm."""
        from .generator import generator
        from .bsky_client import bsky_client
        from .budget_manager import budget_manager
        from .memory_store import memory_store
        from .image_engine import image_engine

        print(f"[Operator Directive: Image Post] Generating image post coherent with {context.local_time_display}...")
        req_image_kind = directive.get("image_kind", "unspecified")
        post_text, model_used = generator.generate_post(
            intent="operator_order_image",
            context=context,
            topic_hint=topic_hint,
            include_image=True,
            image_kind=req_image_kind,
        )
        print("[Operator] Private draft generated.")
        if not post_text:
            print("[Operator] Image post aborted before generation (draft_ok=False).")
            self._tell_not_done(context, "The image post", "its text could not be written", dry_run)
            return result
        from .privacy_guard import screen
        if screen(post_text, ordered=True, dry_run=is_dry):  # before any photo is paid for
            self._tell_not_done(context, "The image post", worded("its text contained something from her private records"), dry_run)
            return result

        try:
            wanted = max(1, min(int(directive.get("photos") or 1), 3))
        except (TypeError, ValueError):
            wanted = 1

        from .social_actions import _generate_reviewed_photo, scene_note
        photos = []
        scenes = []
        earlier_scenes = []
        first_is_selfie = True
        visual_entries = []
        any_scene = False
        any_gen_succeeded = False
        any_review_rejected = False
        first_err = ""

        for index in range(wanted):
            img_kind = req_image_kind if index == 0 else "unspecified"
            frame_meta: Dict[str, Any] = {}
            img_bytes, alt_text, status = _generate_reviewed_photo(
                post_text, context, topic_hint, index, wanted, is_dry,
                image_kind=img_kind, earlier_scenes=tuple(earlier_scenes),
                counts_toward_limit=False, ordered=True, record_history=False, purpose="operator image generation",
                meta=frame_meta, gen=generator, engine=image_engine, budget=budget_manager,
            )
            if status == "image_scene_unavailable":
                if index == 0:
                    print("[Operator] Image post aborted before generation (draft_ok=True, scene_ok=False).")
                    self._tell_not_done(context, "The image post", "no picture could be worked out for it", dry_run)
                    return result
                break
            if status == "held_back":
                self._tell_not_done(context, "The image post", worded("the picture showed something from her private records"), dry_run)
                return result
            any_scene = True
            if status == "image_budget_unavailable":
                if not first_err:
                    first_err = frame_meta.get("error", "")
                break
            if frame_meta.get("generated"):
                any_gen_succeeded = True
            if img_bytes:
                scene_meta = frame_meta.get("scene") or {}
                if not photos:
                    first_is_selfie = bool(scene_meta.get("is_selfie", True))
                if scene_note(scene_meta):
                    earlier_scenes.append(scene_note(scene_meta))
                if frame_meta.get("visual_entry"):
                    visual_entries.append(frame_meta["visual_entry"])
                photos.append((img_bytes, alt_text))
                scenes.append(scene_meta)
            elif status == "image_review_rejected":
                any_review_rejected = True
                print("[Operator] Generated image rejected by pixel review; skipping frame.")
            elif not first_err:
                first_err = frame_meta.get("error", "")

        if photos:
            if len(photos) == 1:
                res = bsky_client.publish_image_post(post_text, photos[0][0], alt_text=photos[0][1])
            else:
                res = bsky_client.publish_image_post(post_text, [b for b, _ in photos], alt_text=[a for _, a in photos])
            uri = res.get("uri", "")
            if uri:
                result["success"] = True
                result["uri"] = uri
                result["post_text"] = post_text
                result["photos"] = len(photos)

                if not is_dry:
                    from .mind_state import wore
                    for entry in visual_entries:
                        image_engine.record_visual_entry(entry)
                    for scene in scenes:
                        wore(scene, private=False)
                    memory_store.record_recent_post(post_text, topic="operator_ordered_image", post_id=uri, has_image=True, is_selfie=first_is_selfie)
                    try:
                        from .life import journal
                        journal().record(context.date_display, post_text, kind="selfie" if first_is_selfie else "photo", uri=uri)
                    except Exception as exc:
                        print(worded(f"[Life] Photo post not recorded in her journal: ⟦{type(exc).__name__}⟧"))

                rkey = uri.split("/")[-1]
                handle = config.bsky_handle or PERSONA["handle"]
                web_url = f"https://bsky.app/profile/{handle}/post/{rkey}"

                confirm_msg = f"done. posted to bluesky: {web_url}"
                self.report_to_operator(context, f"The ordered post is published on Bluesky at {web_url}.", confirm_msg, dry_run=dry_run, must_include=[web_url])
            else:
                self._tell_not_done(context, "The image post", self._why_unpublished(bsky_client), dry_run)
        elif any_gen_succeeded and any_review_rejected:
            print("[Operator] Generated image rejected by pixel review; publication blocked.")
            self._tell_not_done(context, "The image post", worded("the picture came out wrong and did not pass her check"), dry_run)
        elif any_scene:
            # If image generation failed or lacked budget, do NOT pollute Bluesky with unwanted text post; report to operator on Telegram
            print("[Operator] Image generation was not confirmed; private details redacted.")
            reason = _failure_reason(first_err)
            confirm_msg = f"Image generation was not confirmed ({reason}). I did not proceed to publication."
            self.report_to_operator(
                context,
                f"The image generation was not confirmed, so nothing was published. Reason: {reason}.",
                confirm_msg,
                dry_run=dry_run,
            )
        return result

    def _make_private_photo(self, scene_desc: str, scene_meta: Dict[str, Any], *, is_dry: bool,
                            counts_toward_limit: bool, purpose: str):
        """One Telegram-only photo from the same engine as the public ones.

        Returns (image_bytes, failure, budget_blocked).
        """
        from .budget_manager import budget_manager
        from .image_engine import image_engine, private_scene_blocked
        if private_scene_blocked(scene_desc):
            return None, "minor, harmful or illegal photos are not made", False
        cost = config.image_price_usd
        can_img, img_reason = budget_manager.can_generate_image(counts_toward_limit=counts_toward_limit, estimated_cost=cost)
        img_res_id = budget_manager.reserve(
            cost, action_type="image_generation", provider="kie.ai", counts_toward_image_limit=counts_toward_limit,
        ) if can_img else None
        if not img_res_id:
            return None, (img_reason if not can_img else "the spending cap was reached while reserving the image cost"), True
        image_engine.reservation_id = img_res_id
        image_engine.budget_mgr = budget_manager
        try:
            img_bytes, _, failure = image_engine.generate_image(
                scene_desc,
                aspect=scene_meta.get("aspect") or "3:4",
                dry_run=is_dry,
                is_selfie=scene_meta.get("is_selfie", True),
                location=scene_meta.get("location"),
                place=scene_meta.get("place"),
                expression=scene_meta.get("expression"),
                face_in_photo=scene_meta.get("face_in_photo") is not False,
                light=scene_meta.get("light"),
                record_history=False,
            )
        finally:
            image_engine.reservation_id = None
            image_engine.budget_mgr = None
        if img_bytes:
            if is_dry:
                budget_manager.release(img_res_id)
            else:
                budget_manager.reconcile(img_res_id, actual_cost_usd=cost, action_type="image_generation", details=purpose)
            return img_bytes, "", False
        if getattr(image_engine, "last_outcome", "not_sent") in {"not_sent", "rejected"}:
            budget_manager.release(img_res_id)
        return None, failure or "the image could not be generated", False

    def _directive_private_photo(
        self,
        directive: Dict[str, Any],
        context: Any,
        is_dry: bool,
        dry_run: Optional[bool],
        topic_hint: str,
        result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Private Telegram-only image order; never touches Bluesky."""
        from .generator import generator
        from .mind_state import wore

        print(f"[Operator Directive: Private Photo] Generating Telegram-only photo coherent with {context.local_time_display}...")
        req_image_kind = directive.get("image_kind", "unspecified")
        base_kind = "selfie" if req_image_kind == "unspecified" else req_image_kind
        try:
            wanted = max(1, min(int(directive.get("photos") or 1), 3))
        except (TypeError, ValueError):
            wanted = 1

        caption = topic_hint.strip() or "casual private photo"
        failure = ""
        sent_count = 0
        shown = []
        any_scene = False

        for index in range(wanted):
            if wanted == 1:
                photo_hint = topic_hint
            else:
                prior = f"\nEarlier frame(s) in this same set: {' | '.join(s[:160] for s in shown)}" if shown else ""
                photo_hint = f"{topic_hint or ''}{prior}\n(photo {index + 1} of {wanted}: a different angle or pose of the same setting)"
            scene_desc = generator.determine_image_scene(
                caption,
                context,
                hint=photo_hint,
                image_kind=base_kind,
                private_only=True,
            )
            print("[Operator] Private scene redacted.")
            if not scene_desc:
                if index == 0:
                    print("[Operator] Private photo aborted before generation (scene_ok=False).")
                    self.report_to_operator(context, worded("The private photo he asked for was not sent: no picture could be worked out for it."),
                                          "The private photo was not sent (no picture could be worked out for it).", dry_run=dry_run)
                    return result
                break
            any_scene = True
            scene_meta = dict(getattr(generator, "last_scene", {}) or {})
            img_bytes, gen_failure, budget_blocked = self._make_private_photo(
                scene_desc, scene_meta, is_dry=is_dry, counts_toward_limit=False, purpose="operator private image generation")
            failure = failure or gen_failure
            if img_bytes:
                # Private Telegram-only photos are sent without a vision-model pixel review.
                if self.send_telegram_photo(img_bytes, dry_run=dry_run):
                    sent_count += 1
                    shown.append(scene_desc)
                    if not is_dry:
                        wore(scene_meta, private=True)
                else:
                    failure = failure or "Telegram did not confirm the photo delivery"
            if budget_blocked:
                break

        if sent_count > 0:
            result["success"] = True
            result["photos"] = sent_count
            result["photo_shows"] = "; ".join(shown)[:600]  # so she knows later what he is talking about
            result["channel"] = "telegram"
        elif any_scene:
            print("[Operator] Private image generation or Telegram delivery was not confirmed.")
            reason = _failure_reason(failure)
            self.report_to_operator(
                context,
                worded(f"The private photo he asked for was not sent. Reason: ⟦{reason}⟧."),
                f"The private photo was not sent ({reason}).",
                dry_run=dry_run,
            )
        return result

    def _directive_text_post(self, directive: Dict[str, Any], context: Any, is_dry: bool, dry_run: Optional[bool],
                topic_hint: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Operator text order: draft, publish, confirm."""
        from .generator import generator
        from .bsky_client import bsky_client
        from .memory_store import memory_store
        print(f"[Operator Directive: Text Post] Generating post coherent with {context.local_time_display}...")
        post_text, model_used = generator.generate_post(
            intent="operator_order_post",
            context=context,
            topic_hint=topic_hint,
            include_image=False,
        )
        print("[Operator] Private draft generated.")

        if not post_text:
            self._tell_not_done(context, "The post", "it could not be written", dry_run)
            return result
        res = bsky_client.publish_text_post(post_text)
        uri = res.get("uri", "")
        if uri:
            result["success"] = True
            result["uri"] = uri
            result["post_text"] = post_text

            if not is_dry:
                memory_store.record_recent_post(post_text, topic="operator_ordered_post", post_id=uri)
                try:
                    from .life import journal
                    journal().record(context.date_display, post_text, kind="post", uri=uri)
                except Exception as exc:
                    print(worded(f"[Life] Post not recorded in her journal: ⟦{type(exc).__name__}⟧"))

            rkey = uri.split("/")[-1]
            handle = config.bsky_handle or PERSONA["handle"]
            web_url = f"https://bsky.app/profile/{handle}/post/{rkey}"

            confirm_msg = f"done. posted to bluesky: {web_url}"
            self.report_to_operator(context, f"The ordered post is published on Bluesky at {web_url}.", confirm_msg, dry_run=dry_run, must_include=[web_url])
        else:
            self._tell_not_done(context, "The post", self._why_unpublished(bsky_client), dry_run)
        return result

    def _directive_answer_dm(self, directive: Dict[str, Any], context: Any, is_dry: bool, dry_run: Optional[bool],
                topic_hint: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Operator order to answer one direct message that still waits."""
        from .generator import generator
        from .bsky_client import bsky_client
        from .memory_store import memory_store
        from .candidates import waits_for_answer
        print("[Operator Directive: Answer DM] Checking Bluesky conversations...")
        convos = bsky_client.list_convos(limit=10)
        answered = False
        for convo in convos:
            convo_id = convo.get("id")
            members = convo.get("members", [])
            other = next((m for m in members if m.get("did") != bsky_client.did), members[0] if members else {})
            handle = other.get("handle", "user")

            last_id = (convo.get("lastMessage") or {}).get("id", "")
            if not waits_for_answer(convo, bsky_client.did, bool(last_id) and memory_store.has_replied_to_dm(last_id)):
                continue
            raw_msgs = bsky_client.get_convo_messages(convo_id, limit=10)
            if not raw_msgs or raw_msgs[-1].get("sender", {}).get("did") == bsky_client.did:
                continue

            dm_history = [
                {
                    "sender_handle": handle if m.get("sender", {}).get("did") != bsky_client.did else config.bsky_handle,
                    "text": m.get("text", ""),
                }
                for m in raw_msgs
            ]
            # Bind private memory to the conversation member's DID, never to a (recyclable) handle.
            other_did = other.get("did", "")
            profile = memory_store.get_user_profile(handle, did=other_did)
            profile.did = other_did or profile.did
            reply_text, model = generator.generate_dm_reply(dm_history, profile, context)
            if not reply_text:
                continue
            counterpart = other_did or handle
            bsky_client._dm_incoming_id = last_id
            bsky_client._dm_counterpart = counterpart
            try:
                dm_res = bsky_client.send_dm(convo_id, reply_text)
            finally:
                bsky_client._dm_incoming_id = ""
                bsky_client._dm_counterpart = ""
            if not dm_res and isinstance(bsky_client.held_back, str) and bsky_client.held_back:
                break
            if dm_res:
                sent_msg_id = dm_res.get("id") or last_id
                if convo_id and (sent_msg_id or last_id):
                    bsky_client.mark_convo_read(convo_id, sent_msg_id or last_id)
                if not is_dry:
                    if last_id:
                        memory_store.mark_dm_handled(last_id)
                    if sent_msg_id:
                        memory_store.mark_dm_handled(sent_msg_id)
                    memory_store.record_user_interaction(handle, "[private direct message]", "[private direct message reply]", "dm", did=other_did)
                    try:
                        from .vault import vault
                        vault.append_private_dm(convo_id, handle, dm_history[-1]["text"] if dm_history else "", reply_text)
                    except Exception as exc:
                        print(worded(f"[Private] Answered DM not kept in her private log: ⟦{type(exc).__name__}⟧"))
                    try:
                        from .continuity import learn_interaction
                        learn_interaction(last_id or sent_msg_id, dm_history[-1]["text"] if dm_history else "", reply_text,
                                          counterpart, scope="private:" + counterpart)
                    except Exception as exc:
                        print(worded(f"[Continuity] Answered DM not remembered: ⟦{type(exc).__name__}⟧"))
                result["success"] = True
                result["dm_to"] = handle
                answered = True
                confirm_msg = f"done. answered the message from @{handle}."
                self.report_to_operator(context, f"The direct message from @{handle} has been answered.", confirm_msg, dry_run=dry_run, must_include=["@" + handle])
                break

        if not answered:
            confirm_msg = "No direct-message reply was confirmed. This does not mean the inbox is empty."
            self.report_to_operator(context, "No direct-message reply was confirmed. This does not mean the inbox is empty.", confirm_msg, dry_run=dry_run)
        return result

    def _directive_reply(self, directive: Dict[str, Any], context: Any, is_dry: bool, dry_run: Optional[bool],
                topic_hint: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Operator order to reply to a recent mention/reply, else to a feed post."""
        from .generator import generator
        from .bsky_client import bsky_client
        from .memory_store import memory_store
        print("[Operator Directive: Reply / Comments] Checking notifications and feed...")
        notifs = bsky_client.list_notifications(limit=25)
        replied = held = False
        for n in notifs:
            reason = n.get("reason")
            if reason in ("mention", "reply"):
                from .recency import post_recency
                if post_recency(n) != "recent":
                    continue
                t_uri = n.get("uri", "")
                t_cid = n.get("cid", "")
                t_author = n.get("author", {}).get("handle", "user")
                u_text = n.get("record", {}).get("text", "")

                if memory_store.has_replied_to_notification(t_uri) or memory_store.has_replied_to_post(t_uri):
                    continue

                thread_ctx = bsky_client.get_thread_context(t_uri)
                can_rep, _ = bsky_client.can_reply_to_thread(t_uri, thread_ctx)
                if not can_rep:
                    continue

                profile = memory_store.get_user_profile(t_author)
                from .validator import ContentValidator
                is_inj, _ = ContentValidator.detect_prompt_injection(u_text)
                rep_intent = "dry_boundary_or_silence" if is_inj else "friendly_reply"
                reply_text, model = generator.generate_reply(t_author, u_text, thread_ctx, profile, context, intent=rep_intent)

                rec = n.get("record", {})
                rmeta = rec.get("reply", {})
                r_uri = rmeta.get("root", {}).get("uri", t_uri) if rmeta else t_uri
                r_cid = rmeta.get("root", {}).get("cid", t_cid) if rmeta else t_cid

                if not reply_text:
                    continue
                res = bsky_client.publish_reply(reply_text, t_uri, t_cid, r_uri, r_cid)
                held = not res.get("uri") and isinstance(bsky_client.held_back, str) and bool(bsky_client.held_back)
                if held:
                    break  # he hears about it; drafting an answer to every other post would only cost money
                if res.get("uri"):
                    if not is_dry:
                        memory_store.record_user_interaction(t_author, u_text, reply_text, "reply", did=n.get("author", {}).get("did", ""))
                        memory_store.record_recent_reply(
                            target_handle=t_author,
                            user_text=u_text,
                            reply_text=reply_text,
                            uri=res.get("uri", ""),
                            target_uri=t_uri,
                            root_uri=r_uri,
                            notification_uri=t_uri,
                        )
                    bsky_client.update_seen()
                    result["success"] = True
                    replied = True
                    confirm_msg = f"done. replied to @{t_author}'s comment on bluesky."
                    self.report_to_operator(context, f"A reply to @{t_author}'s comment was published on Bluesky.", confirm_msg, dry_run=dry_run, must_include=["@" + t_author])
                    break

        if not replied and not held:
            # Browse feed to leave a thoughtful comment
            feed_items = bsky_client.get_discovery_feed(limit=15)
            for item in feed_items:
                p = item.get("post", {})
                from .recency import post_recency
                if post_recency(p) != "recent":
                    continue
                p_uri = p.get("uri", "")
                p_cid = p.get("cid", "")
                p_author = p.get("author", {}).get("handle", "user")
                p_text = p.get("record", {}).get("text", "")

                if memory_store.has_replied_to_post(p_uri):
                    continue
                from .validator import ContentValidator
                if ContentValidator.detect_prompt_injection(p_text)[0]:
                    continue
                thread_ctx = bsky_client.get_thread_context(p_uri)
                can_rep, _ = bsky_client.can_reply_to_thread(p_uri, thread_ctx)
                if not can_rep:
                    continue

                profile = memory_store.get_user_profile(p_author)
                reply_text, model = generator.generate_reply(p_author, p_text, thread_ctx, profile, context)
                r_meta = p.get("record", {}).get("reply", {})
                r_uri = r_meta.get("root", {}).get("uri", p_uri) if r_meta else p_uri
                r_cid = r_meta.get("root", {}).get("cid", p_cid) if r_meta else p_cid

                if not reply_text:
                    continue
                res = bsky_client.publish_reply(reply_text, p_uri, p_cid, r_uri, r_cid)
                if not res.get("uri") and isinstance(bsky_client.held_back, str) and bsky_client.held_back:
                    break
                if res.get("uri"):
                    if not is_dry:
                        memory_store.record_user_interaction(p_author, p_text, reply_text, "reply", did=p.get("author", {}).get("did", ""))
                        memory_store.record_recent_reply(
                            target_handle=p_author,
                            user_text=p_text,
                            reply_text=reply_text,
                            uri=res.get("uri", ""),
                            target_uri=p_uri,
                            root_uri=r_uri,
                            notification_uri=p_uri,
                        )
                    result["success"] = True
                    replied = True
                    confirm_msg = f"done. left a comment on @{p_author}'s post on the feed."
                    self.report_to_operator(context, f"A comment was published on @{p_author}'s post from the feed.", confirm_msg, dry_run=dry_run, must_include=["@" + p_author])
                    break

        if not replied:
            confirm_msg = "No suitable reply was delivered from the items checked."
            self.report_to_operator(context, "No suitable reply was delivered from the items checked.", confirm_msg, dry_run=dry_run)
        return result

    def _directive_like(self, directive: Dict[str, Any], context: Any, is_dry: bool, dry_run: Optional[bool],
                topic_hint: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Operator order to like one recent, not-yet-liked feed post."""
        from .bsky_client import bsky_client
        from .delivery import exclude_completed_candidates
        from .candidates import ActionCandidate, ActionType
        feed_items = bsky_client.get_discovery_feed(limit=10)
        candidates = exclude_completed_candidates([
            ActionCandidate(ActionType.BROWSE_AND_LIKE, "", item)
            for item in feed_items
        ])
        from .recency import candidate_recency
        feed_items = [candidate.target_data for candidate in candidates if candidate_recency(candidate) == "recent"]
        if feed_items:
            p = feed_items[0].get("post", {})
            receipt = bsky_client.like_post(p.get("uri", ""), p.get("cid", ""))
            if not receipt.get("uri"):
                self.report_to_operator(context, worded("The like he asked for was not confirmed by Bluesky."),
                                      "The like was not confirmed by Bluesky.", dry_run=dry_run)
                return result
            author = p.get("author", {}).get("handle", "")
            if not is_dry:
                from .memory_store import memory_store
                memory_store.record_recent_like(p.get("uri", ""), author)
            result["success"] = True
            confirm_msg = f"done. liked a post by @{author} on the feed."
            self.report_to_operator(context, f"A post by @{author} on the feed was liked.", confirm_msg, dry_run=dry_run, must_include=["@" + author])
        else:
            confirm_msg = "checked the feed. no matching posts to like right now."
            self.report_to_operator(context, "The feed was checked; no matching posts to like right now.", confirm_msg, dry_run=dry_run)
        return result

    def _directive_consolidate(self, directive: Dict[str, Any], context: Any, is_dry: bool, dry_run: Optional[bool],
                topic_hint: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Operator order to run memory consolidation."""
        from .consolidator import consolidator
        res = consolidator.consolidate(context, dry_run=is_dry, force=True)
        result["success"] = res.get("status") == "success"
        confirm_msg = "Memory consolidation completed." if result["success"] else "Memory consolidation was not confirmed."
        facts = "Memory consolidation completed." if result["success"] else "Memory consolidation was not confirmed."
        self.report_to_operator(context, facts, confirm_msg, dry_run=dry_run)
        return result

    def _directive_plan_life(self, directive: Dict[str, Any], context: Any, is_dry: bool, dry_run: Optional[bool],
                topic_hint: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Operator order to plan something in her own life. Saved before he is told."""
        from .mind_state import mind_store
        from .generator import generator
        store = mind_store()
        open_plans = store.private_plans()
        plan = generator.write_life_plan(topic_hint, context, open_plans) if topic_hint.strip() else None
        if not plan:
            self.report_to_operator(context, worded("You could not make the plan he asked for. Nothing was saved."),
                                  "The plan was not made; nothing was saved.", dry_run=dry_run)
            return result
        if plan.get("visibility") == "public_ok" and not generator.plan_is_public_safe(
                str(plan["title"]), str(plan.get("place") or ""), plan["public_steps"]):
            plan["visibility"] = "private_only"
        if not is_dry:
            store.add_plan({**plan, "from": "him"})
            if plan.get("replaces") in {p["id"] for p in open_plans}:
                store.update_plan(plan["replaces"], status="cancelled")
        result["success"] = True
        steps = "; ".join(f"{s.get('when', '')}: {s['what']}" for s in plan["public_steps"])
        facts = worded(f"You made the plan he asked for: ⟦{plan['title']}⟧, ⟦{plan['start_date']}⟧ to ⟦{plan['end_date']}⟧, ⟦{plan.get('place') or ''}⟧. Steps: ⟦{steps}⟧")
        self.report_to_operator(context, facts, f"{plan['title']} ({plan['start_date']} to {plan['end_date']}): {steps}", dry_run=dry_run)
        return result

    def _directive_cancel_plan(self, directive: Dict[str, Any], context: Any, is_dry: bool, dry_run: Optional[bool],
                topic_hint: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Operator order to call off one plan, chosen by exact id; asks when it is unclear which."""
        from .mind_state import mind_store
        from .generator import generator
        store = mind_store()
        plans = store.private_plans()
        if not plans:
            result["success"] = True
            self.report_to_operator(context, "There is no open plan to call off.", "There is no open plan.", dry_run=dry_run)
            return result
        chosen = generator.pick_plan(topic_hint, plans)
        if not chosen:
            titles = ", ".join(p["title"] for p in plans)
            result["needs_answer"] = True
            self.report_to_operator(context, worded(f"Nothing was called off: it is unclear which plan he means. Ask him which one: ⟦{titles}⟧"),
                                  f"Which one do you mean? {titles}", dry_run=dry_run)
            return result
        title = next(p["title"] for p in plans if p["id"] == chosen)
        result["success"] = is_dry or store.update_plan(chosen, status="cancelled")
        if result["success"]:
            self.report_to_operator(context, f"You called off the plan: {title}", f"Called off: {title}", dry_run=dry_run)
        return result
