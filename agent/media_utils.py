"""Shared media encoding and compression helpers."""
from __future__ import annotations

import io
from typing import Callable, Optional, Tuple


def compress_jpeg_to_limit(
    image_bytes: bytes,
    target_bytes: int,
    *,
    hard_limit_bytes: Optional[int] = None,
    initial_quality: int = 90,
    min_quality: int = 50,
    quality_step: int = 5,
    min_side: int = 320,
    scale_factor: float = 0.85,
    on_decode_error: Optional[Callable[[BaseException], None]] = None,
) -> Tuple[Optional[bytes], int, int]:
    """Recompress (and downscale if needed) image bytes to JPEG within a byte limit.

    Returns ``(jpeg_bytes, width, height)``, or ``(None, 0, 0)`` if the bytes cannot
    be decoded or the encoded result exceeds ``hard_limit_bytes`` (defaults to
    ``target_bytes``).
    """
    from PIL import Image

    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            im = opened.convert("RGB")
    except Exception as error:
        if on_decode_error is not None:
            on_decode_error(error)
        return None, 0, 0

    def _encode(img, quality: int) -> bytes:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()

    quality = initial_quality
    data = _encode(im, quality)
    while len(data) > target_bytes and quality > min_quality:
        quality = max(min_quality, quality - quality_step)
        data = _encode(im, quality)
    while len(data) > target_bytes and min(im.size) > min_side:
        new_size = (
            max(min_side, int(im.width * scale_factor)),
            max(min_side, int(im.height * scale_factor)),
        )
        im = im.resize(new_size, Image.Resampling.LANCZOS)
        data = _encode(im, quality)

    limit = target_bytes if hard_limit_bytes is None else hard_limit_bytes
    if len(data) > limit:
        return None, 0, 0
    return data, im.width, im.height
