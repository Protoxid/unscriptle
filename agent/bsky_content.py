"""Text facets, languages, and images: what a Bluesky post contains and what is uploaded for one."""
from __future__ import annotations

import io
import json
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

from PIL import Image

from .diagnostics import hidden
from .config import config


class BskyContent:
    """What a post contains, and how text and images are prepared for one."""

    @staticmethod
    def _is_safe_bsky_image_url(url: str) -> bool:
        """Allows only HTTPS image URLs served from official Bluesky CDN hosts."""
        if not isinstance(url, str) or not url.strip():
            return False
        try:
            p = urllib.parse.urlsplit(url.strip())
            return (
                p.scheme == "https"
                and p.hostname in {"cdn.bsky.app", "av-cdn.bsky.app"}
                and not p.username
                and not p.password
                and p.port in (None, 443)
            )
        except (ValueError, TypeError):
            return False

    @classmethod
    def extract_image_urls(cls, post_dict: Dict[str, Any]) -> List[str]:
        """
        Safely extracts hydrated Bluesky CDN image URLs (preferring thumb over fullsize)
        from a post view or quoted embed view.
        """
        if not isinstance(post_dict, dict):
            return []
        embed = post_dict.get("embed") or {}
        if not isinstance(embed, dict):
            return []

        image_lists: List[Any] = []
        if isinstance(embed.get("images"), list):
            image_lists.append(embed["images"])
        if isinstance(embed.get("media", {}).get("images"), list):
            image_lists.append(embed["media"]["images"])

        rec_view = embed.get("record", {})
        if isinstance(rec_view, dict):
            nested_rec = rec_view.get("record") if isinstance(rec_view.get("record"), dict) else rec_view
            for sub_embed in (nested_rec.get("embeds") or []) if isinstance(nested_rec, dict) else []:
                if isinstance(sub_embed, dict):
                    if isinstance(sub_embed.get("images"), list):
                        image_lists.append(sub_embed["images"])
                    if isinstance(sub_embed.get("media", {}).get("images"), list):
                        image_lists.append(sub_embed["media"]["images"])

        urls: List[str] = []
        for images in image_lists:
            for img in images:
                if not isinstance(img, dict):
                    continue
                candidate = str(img.get("thumb") or img.get("fullsize") or "").strip()
                if cls._is_safe_bsky_image_url(candidate) and candidate not in urls:
                    urls.append(candidate)
                    if len(urls) >= 4:
                        return urls
        return urls

    @classmethod
    def has_attached_images(cls, post_dict: Dict[str, Any]) -> bool:
        """Returns True if a post view or raw notification record contains image embeds."""
        if not isinstance(post_dict, dict):
            return False
        if cls.extract_image_urls(post_dict):
            return True
        record_embed = post_dict.get("record", {}).get("embed") or {}
        if isinstance(record_embed, dict):
            imgs = record_embed.get("images") or record_embed.get("media", {}).get("images") or []
            if isinstance(imgs, list) and imgs:
                return True
        return False

    def fetch_post_images(self, urls: List[str], max_images: int = 2) -> List[str]:
        """
        Downloads up to max_images safe Bluesky CDN images and converts them into
        compact data:image/jpeg;base64 URLs for multimodal vision inspection.
        Never fetches in offline mode.
        """
        from .runtime import MODE
        if MODE.get() == "offline" or not urls or max_images <= 0:
            return []
        from .generator import _encode_review_image_data_url
        import requests

        data_urls: List[str] = []
        for url in dict.fromkeys(urls):
            if len(data_urls) >= max_images:
                break
            if not self._is_safe_bsky_image_url(url):
                continue
            try:
                with requests.get(
                    url,
                    timeout=(4, 8),
                    stream=True,
                    allow_redirects=False,
                    headers={"User-Agent": "PersonaBase/1.0"},
                ) as resp:
                    if resp.status_code != 200:
                        continue
                    ctype = resp.headers.get("Content-Type", "").lower()
                    if not ctype.startswith("image/"):
                        continue
                    body = bytearray()
                    too_large = False
                    for chunk in resp.iter_content(8192):
                        body.extend(chunk)
                        if len(body) > 5_000_000:
                            too_large = True
                            break
                    if too_large or not body:
                        continue
                    data_urls.append(_encode_review_image_data_url(bytes(body)))
            except Exception as error:
                hidden("pictures", error)
                continue
        return data_urls

    @staticmethod
    def extract_image_alt_texts(post_dict: Dict[str, Any]) -> List[str]:
        """
        Safely extracts user-provided accessibility alt text from image embeds.
        Returns a list of sanitized alt text strings.
        """
        if not isinstance(post_dict, dict):
            return []
        embed = post_dict.get("embed") or {}
        record_embed = post_dict.get("record", {}).get("embed") or {}
        images = []
        if isinstance(embed, dict):
            images = embed.get("images") or embed.get("media", {}).get("images") or []
        if not images and isinstance(record_embed, dict):
            images = record_embed.get("images") or record_embed.get("media", {}).get("images") or []

        alt_texts = []
        if isinstance(images, list):
            for img in images:
                if isinstance(img, dict) and img.get("alt"):
                    alt = str(img["alt"]).strip()
                    if alt:
                        from .validator import ContentValidator
                        alt_texts.append(ContentValidator.sanitize_untrusted_input(alt))
        return alt_texts

    @classmethod
    def extract_embed_summary(cls, post_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Safely extracts readable quoted-post text and external link-card metadata from a post embed."""
        if not isinstance(post_dict, dict):
            return {}
        embed = post_dict.get("embed") or {}
        if not isinstance(embed, dict):
            return {}

        from .validator import ContentValidator
        summary: Dict[str, Any] = {}

        rec_container = embed.get("record")
        if isinstance(rec_container, dict):
            view_rec = rec_container.get("record") if isinstance(rec_container.get("record"), dict) else rec_container
            if isinstance(view_rec, dict):
                val = view_rec.get("value") if isinstance(view_rec.get("value"), dict) else view_rec.get("record")
                q_text = val.get("text", "") if isinstance(val, dict) else ""
                if isinstance(q_text, str) and q_text.strip():
                    q_author = (view_rec.get("author") or {}).get("handle", "")
                    summary["quoted_post"] = {
                        "author": str(q_author),
                        "text": ContentValidator.sanitize_untrusted_input(q_text)[:350],
                        "uri": str(view_rec.get("uri") or ""),
                    }

        ext = embed.get("external")
        if not isinstance(ext, dict) and isinstance(embed.get("media"), dict):
            ext = embed["media"].get("external")
        if isinstance(ext, dict):
            title = str(ext.get("title") or "").strip()
            desc = str(ext.get("description") or "").strip()
            uri = str(ext.get("uri") or "").strip()
            if title or desc or uri:
                summary["external_card"] = {
                    "title": ContentValidator.sanitize_untrusted_input(title)[:140],
                    "description": ContentValidator.sanitize_untrusted_input(desc)[:220],
                    "uri": uri,
                }

        return summary

    @staticmethod
    def detect_langs(text: str) -> List[str]:
        """Infers Bluesky language tags from outgoing text without mislabeling single-language posts."""
        from .languages import tags
        return tags(text)

    @staticmethod
    def _trim_url(raw: str) -> str:
        url = raw.rstrip(".,!?:;\"'<>»")
        for opener, closer in (("(", ")"), ("[", "]"), ("{", "}")):
            while url.endswith(closer) and url.count(closer) > url.count(opener):
                url = url[:-1].rstrip(".,!?:;\"'<>»")
        return url

    @staticmethod
    def parse_facets(text: str) -> List[Dict[str, Any]]:
        """Parses hashtags and URLs, formatting them as AT Protocol facets with UTF-8 byte offsets."""
        facets = []
        # 1. Hashtags (ATProto maxGraphemes=64, maxLength=640 bytes)
        tag_pattern = re.compile(r'(?:^|\s)(#([^\s#.,!?:;()\[\]{}"\'<>]+))')
        for match in tag_pattern.finditer(text):
            tag_val = match.group(2)
            if len(tag_val) > 64 or len(tag_val.encode("utf-8")) > 640:
                continue
            start_char = match.start(1)
            end_char = match.end(1)
            start_byte = len(text[:start_char].encode("utf-8"))
            end_byte = len(text[:end_char].encode("utf-8"))
            facets.append({
                "index": {"byteStart": start_byte, "byteEnd": end_byte},
                "features": [{"$type": "app.bsky.richtext.facet#tag", "tag": tag_val}],
            })

        # 2. URLs / links
        url_pattern = re.compile(r'https?://[^\s]+')
        for match in url_pattern.finditer(text):
            url_val = BskyContent._trim_url(match.group(0))
            try:
                parsed = urllib.parse.urlsplit(url_val)
                if parsed.scheme not in ("http", "https") or not parsed.hostname:
                    continue
            except ValueError:
                continue
            start_char = match.start(0)
            end_char = start_char + len(url_val)
            start_byte = len(text[:start_char].encode("utf-8"))
            end_byte = len(text[:end_char].encode("utf-8"))
            facets.append({
                "index": {"byteStart": start_byte, "byteEnd": end_byte},
                "features": [{"$type": "app.bsky.richtext.facet#link", "uri": url_val}],
            })

        facets.sort(key=lambda f: f["index"]["byteStart"])
        return facets

    def build_facets(self, text: str) -> List[Dict[str, Any]]:
        """Builds hashtag, link, and @mention facets (DID resolution skipped when offline or dry-run)."""
        facets = self.parse_facets(text)
        from .runtime import MODE
        mention_pattern = re.compile(
            r'(?:^|(?<=[\s(]))(@([a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)+))'
        )
        for match in mention_pattern.finditer(text):
            handle = match.group(2).lower()
            start_char = match.start(1)
            end_char = match.end(1)
            start_byte = len(text[:start_char].encode("utf-8"))
            end_byte = len(text[:end_char].encode("utf-8"))
            if any(f["index"]["byteStart"] <= start_byte < f["index"]["byteEnd"] for f in facets):
                continue
            if handle in self._did_cache:
                did = self._did_cache[handle]
            elif MODE.get() != "offline" and not self.dry_run:
                did = self.resolve_handle(handle)
                self._did_cache[handle] = did
            else:
                did = None
            if did:
                facets.append({
                    "index": {"byteStart": start_byte, "byteEnd": end_byte},
                    "features": [{"$type": "app.bsky.richtext.facet#mention", "did": did}],
                })
        facets.sort(key=lambda f: f["index"]["byteStart"])
        return facets

    @staticmethod
    def _prepare_jpeg_for_bluesky(image_bytes: bytes, target_bytes: int = 950_000):
        """Recompress (and downscale if needed) to JPEG <= target_bytes. Returns (bytes, width, height) or (None, 0, 0)."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:
                im = opened.convert("RGB")
        except Exception as error:
            hidden("pictures", error)
            return None, 0, 0

        def _encode(img, quality: int) -> bytes:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality, optimize=True)
            return buf.getvalue()

        quality = 90
        data = _encode(im, quality)
        while len(data) > target_bytes and quality > 50:
            quality -= 5
            data = _encode(im, quality)
        while len(data) > target_bytes and min(im.size) > 320:
            new_size = (max(320, int(im.width * 0.85)), max(320, int(im.height * 0.85)))
            im = im.resize(new_size, Image.Resampling.LANCZOS)
            data = _encode(im, quality)
        if len(data) > 1_000_000:
            return None, 0, 0
        return data, im.width, im.height

    def upload_image_blob(self, image_bytes: bytes) -> Optional[Dict[str, Any]]:
        """Compresses image to <950KB JPEG and uploads blob via com.atproto.repo.uploadBlob."""
        from .runtime import may_publish
        if self.dry_run or not may_publish():
            print(f"[DRY-RUN] Would upload image blob ({len(image_bytes)} bytes)")
            return {
                "$type": "blob",
                "ref": {"$link": "simulated-blob-cid"},
                "mimeType": "image/jpeg",
                "size": len(image_bytes),
            }

        compressed_bytes, _, _ = self._prepare_jpeg_for_bluesky(image_bytes)
        if compressed_bytes is None:
            return None

        if not self.ensure_session():
            return None

        url = f"{config.bsky_xrpc_base}/com.atproto.repo.uploadBlob"
        req = urllib.request.Request(
            url,
            data=compressed_bytes,
            headers={"Content-Type": "image/jpeg", "Authorization": f"Bearer {self.jwt}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                return res.get("blob")
        except Exception as e:
            print(f"[BlueskyClient] Failed to upload image blob: {type(e).__name__}")
            return None
