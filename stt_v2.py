"""
stt_v2.py
─────────────────────────────────────────────────────────────────
Yo'l 2: Gemini STT Pipeline
  Audio → Audio filter → Gemini STT → Matn filter → Sifat baho
  → Status → metadata_v2.jsonl
"""

from filter_audio import filter_audio
from filter_text import filter_text_v2
from gemini_utils import transcribe_audio_gemini, score_transcription, determine_status_v2
from config import (
    V2_SNR_MIN, V2_DURATION_MIN, V2_DURATION_MAX,
    V2_SILENCE_MAX, V2_WORD_MIN, V2_REPEAT_MAX,
    V2_SCORE_AUTO_APPROVE, V2_SCORE_AUTO_REJECT,
)


def process_segment_v2(segment: dict, filters: dict) -> dict:
    result = {**segment, "pipeline": "gemini_stt", "status": "pending"}

    # ── 1. Audio filtri ───────────────────────────────────────────
    ok, reason = filter_audio(
        segment,
        snr_min=filters.get("snr_min", V2_SNR_MIN),
        duration_min=filters.get("duration_min", V2_DURATION_MIN),
        duration_max=filters.get("duration_max", V2_DURATION_MAX),
        silence_max=filters.get("silence_max", V2_SILENCE_MAX),
        check_language=filters.get("check_language", False),
    )

    # filter_audio segment dictni yangilaydi — snr_score, silence_ratio
    # shu qiymatlarni result ga ko'chiramiz
    result["snr_score"]     = segment.get("snr_score")
    result["silence_ratio"] = segment.get("silence_ratio")

    if not ok:
        return {**result, "status": "filtered", "reason": f"audio: {reason}"}

    # ── 2. Gemini STT ─────────────────────────────────────────────
    try:
        text = transcribe_audio_gemini(segment["file"])
    except Exception as e:
        return {**result, "status": "filtered", "reason": f"Gemini STT xato: {e}"}

    if not text or "[TUSHUNARSIZ]" in text:
        return {**result, "status": "filtered", "reason": "tushunarsiz audio"}

    result["transcription"] = text

    # ── 3. Matn filtri ────────────────────────────────────────────
    ok, reason = filter_text_v2(
        text,
        word_min=filters.get("word_min", 5),
        repeat_max=filters.get("repeat_max", 50.0),
        check_mixed=filters.get("check_mixed", True),
    )
    if not ok:
        return {**result, "status": "filtered", "reason": f"matn: {reason}"}

    # ── 4. Gemini sifat bahosi ────────────────────────────────────
    score = score_transcription(text)
    result["gemini_score"] = score

    status = determine_status_v2(
        score,
        auto_approve_min=filters.get("score_approve_min", 4),
        auto_reject_max=filters.get("score_reject_max", 2),
    )
    result["status"] = status

    return result
