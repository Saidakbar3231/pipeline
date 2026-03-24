"""
app.py — Flask web server (Gradio o'rniga)
Ishga tushirish: python app.py
Brauzerda: http://127.0.0.1:7861
"""

import os
import json
import threading
import zipfile
import shutil
import time
from datetime import datetime
from pathlib import Path
from flask import Flask, request, jsonify, send_file, render_template, abort, session, redirect, url_for
from pipeline_extensions import extensions_bp

from config import (
    V1_DURATION_MIN, V1_DURATION_MAX, V1_SILENCE_MAX,
    V1_WORD_MIN, V1_REPEAT_MAX, V1_CHANGE_MAX,
    V2_DURATION_MIN, V2_DURATION_MAX,
    V2_SCORE_AUTO_APPROVE, V2_SCORE_AUTO_REJECT,
    SEGMENTS_DIR, DOWNLOAD_DIR, OUTPUT_DIR,
)

app = Flask(__name__)
app.register_blueprint(extensions_bp)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB
app.secret_key = 'aisha-pipeline-secret-2026'

# ── PAROL HIMOYASI ─────────────────────────────────────────────
ACCESS_PASSWORD = "aisha2026"   # ← bu yerni o'zgartiring
# ──────────────────────────────────────────────────────────────

UPLOAD_TMP = "uploads_tmp"
os.makedirs(UPLOAD_TMP, exist_ok=True)
os.makedirs(SEGMENTS_DIR, exist_ok=True)
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
# GLOBAL STATE
# ═══════════════════════════════════════════════════════════════
_state = {
    "running": False,
    "log": [],
    "stats_v1": {"total": 0, "approved": 0, "pending": 0, "rejected": 0, "filtered": 0},
    "stats_v2": {"total": 0, "approved": 0, "pending": 0, "rejected": 0, "filtered": 0},
    "done": False,
    "notify": "",
    "output_files": [],
    "results_preview": [],
    "v_results": [],
    "v_review_idx": 0,
    "progress_current": 0,
    "progress_total": 0,
    "progress_stage": "",
}


def _log(msg: str):
    _state["log"].append(msg)
    try:
        print(msg)
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════
# PIPELINE
# ═══════════════════════════════════════════════════════════════
def _run_pipeline(params: dict, json_file_path: str = None):
    global _state
    _state = {
        "running": True, "log": [], "done": False,
        "stats_v1": {"total": 0, "approved": 0, "pending": 0, "rejected": 0, "filtered": 0},
        "stats_v2": {"total": 0, "approved": 0, "pending": 0, "rejected": 0, "filtered": 0},
        "notify": "", "output_files": [],
        "v_results": [], "v_review_idx": 0,
        "last_jsonl": "", "last_csv": "", "last_audio_dir": "",
        "progress_current": 0, "progress_total": 0, "progress_stage": "Tayyorlanmoqda...",
    }

    def thread_fn():
        try:
            import gemini_utils
            from downloader import download_youtube, download_from_huggingface
            from audio_utils import vad_chunk
            from exporter import save_report, append_jsonl, save_all

            pipeline_choice = params.get("pipeline_choice", "Yo'l 2 — Aisha v2 Model")
            source_type     = params.get("source_type", "Local papka")
            gemini_api_key  = params.get("gemini_api_key", "")
            aisha_api_key   = params.get("aisha_api_key", "")
            yt_url          = params.get("yt_url", "")
            hf_name         = params.get("hf_name", "")
            hf_config       = params.get("hf_config", "")
            hf_split        = params.get("hf_split", "train")
            hf_audio_col    = params.get("hf_audio_col", "audio")
            hf_dataset_token= params.get("hf_dataset_token", "")
            local_dir       = params.get("local_dir", "")
            noise_reduce    = params.get("noise_reduce", True)
            noise_strength  = float(params.get("noise_strength", 0.75))
            out_name_v1     = params.get("out_name_v1", "metadata_v1")
            out_name_v2     = params.get("out_name_v2", "metadata_v2")
            out_name_v3     = params.get("out_name_v3", "metadata_v3")
            write_mode      = params.get("write_mode", "new")
            fmt_jsonl       = params.get("fmt_jsonl", True)
            fmt_csv         = params.get("fmt_csv", True)
            selected_cols   = params.get("selected_cols",
                ["file_name", "transcription", "duration", "source", "status", "reason", "source_url"])
            dur_min = float(params.get("dur_min", V1_DURATION_MIN))
            dur_max = float(params.get("dur_max", V1_DURATION_MAX))

            do_v1 = "Yo'l 1" in pipeline_choice
            do_v2 = "Yo'l 2" in pipeline_choice
            do_v3 = "Yo'l 3" in pipeline_choice

            if do_v2 and gemini_api_key and gemini_api_key.strip():
                try:
                    from google import genai
                    gemini_utils._client = genai.Client(api_key=gemini_api_key.strip())
                    _log("✅ Model API key o'rnatildi")
                except Exception as e:
                    _log(f"⚠️ API key xato: {e}")

            v1_filters = {
                "snr_min": 0.0, "duration_min": dur_min, "duration_max": dur_max,
                "silence_max": V1_SILENCE_MAX, "word_min": V1_WORD_MIN,
                "repeat_max": V1_REPEAT_MAX, "check_language": False, "check_mixed": False,
                "gemini_change_max": V1_CHANGE_MAX,
            }
            v1_polish = {
                "enabled": True, "normalize_numbers": True, "fix_spelling": True,
                "fix_punctuation": True, "transliterate_ru": False,
            }
            v2_filters = {
                "duration_min": dur_min, "duration_max": dur_max,
                "filter_background_music":  params.get("filter_music", True),
                "filter_multiple_speakers": params.get("filter_multi", True),
                "filter_noisy":             params.get("filter_noisy", False),
                "filter_long_silence":      params.get("filter_silence", True),
                "filter_capitalize":        params.get("filter_capitalize", True),
                "filter_num_to_words":      params.get("filter_num_words", True),
                "filter_latin_only":        params.get("filter_latin_only", True),
                "filter_no_translate":      params.get("filter_no_translate", True),
                "filter_no_noise_tags":     params.get("filter_no_noise_tags", True),
                "filter_no_repeat_prompt":  params.get("filter_no_repeat_prompt", True),
            }

            # Metadata normalizatsiya filtrlari
            norm_filters = {
                "capitalize":    params.get("norm_capitalize",    True),
                "num_words":     params.get("norm_num_words",     True),
                "apostrophe":    params.get("norm_apostrophe",    True),
                "duplicate":     params.get("norm_duplicate",     True),
                "punct":         params.get("norm_punct",         False),
                "quotes":        params.get("norm_quotes",        True),
                "sentence_case": params.get("norm_sentence_case", True),
                "double_space":  params.get("norm_double_space",  True),
                "clean_json":    params.get("norm_clean_json",    True),
                "ellipsis":      params.get("norm_ellipsis",      False),
                "dash":          params.get("norm_dash",          False),
                "cyrillic":      params.get("norm_cyrillic",      True),
                "brackets":      params.get("norm_brackets",      True),
                "html":          params.get("norm_html",          True),
                "only_digits":   params.get("norm_only_digits",   True),
                "broken_hyphen": params.get("norm_broken_hyphen", False),
                "multi_comma":   params.get("norm_multi_comma",   True),
            }

            now    = datetime.now()
            ts     = now.strftime("%H%M%S")
            date_s = now.strftime("%Y-%m-%d")
            is_new = write_mode == "new"

            date_dir       = os.path.join("outputs", date_s)
            meta_dir       = os.path.join(date_dir, "metadata")
            audio_out_dir  = os.path.join(date_dir, "audios", f"audio_{ts}")
            os.makedirs(meta_dir, exist_ok=True)
            os.makedirs(audio_out_dir, exist_ok=True)

            sfx      = f"_{ts}" if is_new else ""
            v1_out_j = os.path.join(meta_dir, f"{out_name_v1}{sfx}.jsonl")
            v1_out_c = os.path.join(meta_dir, f"{out_name_v1}{sfx}.csv")
            v2_out_j = os.path.join(meta_dir, f"{out_name_v2}{sfx}.jsonl")
            v2_out_c = os.path.join(meta_dir, f"{out_name_v2}{sfx}.csv")
            all_v1, all_v2 = [], []

            if os.path.exists(SEGMENTS_DIR):
                shutil.rmtree(SEGMENTS_DIR)
            os.makedirs(SEGMENTS_DIR, exist_ok=True)

            # ── V3 ──────────────────────────────────────────────
            if do_v3:
                if not json_file_path:
                    _log("❌ JSON fayl yuklanmagan"); return
                try:
                    import random
                    from json_processor import process_json_python_filter
                    now_v3   = datetime.now()
                    ts_v3    = now_v3.strftime("%H%M%S")
                    date_v3  = now_v3.strftime("%Y-%m-%d")

                    # Chiqish papkasi — sana bo'yicha
                    date_dir_v3  = os.path.join("outputs", date_v3)
                    meta_dir_v3  = os.path.join(date_dir_v3, "metadata")
                    os.makedirs(meta_dir_v3, exist_ok=True)

                    v3_out_dir = os.path.join(date_dir_v3, out_name_v3.strip() or "v3")
                    os.makedirs(v3_out_dir, exist_ok=True)

                    _state["progress_stage"]   = "Yo'l 3 filtrlash..."
                    _state["progress_total"]   = 1
                    _state["progress_current"] = 0
                    all_results = process_json_python_filter(
                        json_path=json_file_path, output_dir=v3_out_dir, log_cb=_log)
                    _state["progress_current"] = 1

                    total_v3 = len(all_results)
                    _log(f"📊 Jami {total_v3} ta chunk yaratildi")

                    # Statistika
                    _state["stats_v1"]["total"]    = total_v3
                    _state["stats_v1"]["approved"] = total_v3
                    _state["stats_v1"]["filtered"] = 0

                    # Random 100 ta review uchun
                    if total_v3 > 100:
                        review_sample = random.sample(all_results, 100)
                        _log(f"🎲 Review uchun {total_v3} dan 100 ta random tanlandi")
                    else:
                        review_sample = all_results

                    _state["v_results"]     = review_sample
                    _state["v_review_idx"]  = 0

                    # JSONL fayl yo'lini topish (json_processor ichida yaratiladi)
                    jsonl_files = []
                    for root, dirs, files in os.walk(v3_out_dir):
                        for fn in files:
                            if fn.endswith(".jsonl"):
                                jsonl_files.append(os.path.join(root, fn))

                    # Audio papkani topish
                    audio_dirs = []
                    for root, dirs, files in os.walk(v3_out_dir):
                        for d in dirs:
                            if d.startswith("audio_v3_"):
                                audio_dirs.append(os.path.join(root, d))

                    audio_dir_v3 = audio_dirs[-1] if audio_dirs else v3_out_dir
                    jsonl_v3     = jsonl_files[-1] if jsonl_files else ""

                    # Output files yangilash
                    out_files_v3 = [p for p in jsonl_files if os.path.exists(p)]
                    _state["output_files"]   = out_files_v3
                    _state["last_jsonl"]     = jsonl_v3
                    _state["last_csv"]       = ""
                    _state["last_audio_dir"] = os.path.abspath(audio_dir_v3)

                    # Fayl hajmini log qilish
                    if jsonl_v3 and os.path.exists(jsonl_v3):
                        size_kb = os.path.getsize(jsonl_v3) / 1024
                        _log(f"📄 Saqlandi: {jsonl_v3}  ({size_kb:.1f} KB, {total_v3} ta yozuv)")

                    _state["notify"] = (
                        f"✅ {date_v3}/{out_name_v3}/dataset_v3_{ts_v3}.jsonl\n"
                        f"🎵 Audiolar: {os.path.basename(audio_dir_v3)}/\n"
                        f"📊 Jami: {total_v3} ta chunk"
                    )
                    _log("🎉 V3 pipeline yakunlandi.")
                except Exception as e:
                    import traceback
                    _log(f"❌ V3 xato: {e}\n{traceback.format_exc()}")
                return

            # ── Audio yuklash ────────────────────────────────────
            _log("🎵 Audio yuklash boshlandi...")
            _state["progress_stage"] = "Audio yuklanmoqda..."
            audio_items = []

            if source_type == "YouTube URL":
                if not yt_url.strip(): _log("❌ YouTube URL kiritilmagan"); return
                for item in download_youtube(yt_url.strip(), _log, run_id=ts):
                    audio_items.append(item)

            elif source_type == "JSON URL fayl":
                if not json_file_path: _log("❌ JSON fayl yuklanmagan"); return
                try:
                    from json_processor import extract_chunks_from_json
                    json_chunk_dir = os.path.join(OUTPUT_DIR, "json_chunks", ts)
                    for item in extract_chunks_from_json(json_file_path, json_chunk_dir, log_cb=_log):
                        audio_items.append(item)
                except Exception as e:
                    _log(f"❌ JSON xato: {e}"); return

            elif source_type == "HuggingFace Dataset":
                if not hf_name.strip(): _log("❌ Dataset nomi kiritilmagan"); return
                for item in download_from_huggingface(
                    hf_name.strip(), split=hf_split or "train",
                    audio_column=hf_audio_col or "audio",
                    hf_token=hf_dataset_token or None,
                    config=hf_config or None,
                    progress_cb=_log):
                    audio_items.append(item)

            elif source_type == "Local papka":
                raw_path = os.path.normpath(local_dir.strip().strip('"').strip("'"))
                if not raw_path: _log("❌ Path kiritilmagan"); return
                if os.path.isfile(raw_path):
                    if raw_path.lower().endswith((".wav",".mp3",".ogg",".flac",".m4a")):
                        audio_items.append({"file": raw_path, "file_name": os.path.basename(raw_path),
                                            "source": "local", "source_url": raw_path})
                    else: _log(f"❌ Audio fayl emas: {raw_path}"); return
                elif os.path.isdir(raw_path):
                    for f in sorted(os.listdir(raw_path)):
                        if f.lower().endswith((".wav",".mp3",".ogg",".flac",".m4a")):
                            fp = os.path.join(raw_path, f)
                            audio_items.append({"file": fp, "file_name": f, "source": "local", "source_url": fp})
                    if not audio_items: _log(f"❌ Papkada audio topilmadi: {raw_path}"); return
                else: _log(f"❌ Topilmadi: {raw_path}"); return

            _log(f"📁 {len(audio_items)} ta audio fayl topildi")

            # ── VAD ─────────────────────────────────────────────
            _log("✂️ VAD qirqilmoqda...")
            _state["progress_stage"] = "Audio bo'linmoqda (VAD)..."
            segments = []
            for item in audio_items:
                try:
                    segs = vad_chunk(item, min_sec=dur_min, max_sec=dur_max,
                                     noise_reduce=noise_reduce, noise_strength=noise_strength)
                    segments.extend(segs)
                except Exception as e:
                    _log(f"  ⚠️ {item.get('file_name','?')}: {e}")
            _log(f"📊 Jami {len(segments)} ta segment")
            _state["progress_total"]   = len(segments)
            _state["progress_current"] = 0
            _state["progress_stage"]   = "Pipeline ishlamoqda..."

            # ── Pipeline ─────────────────────────────────────────
            for i, seg in enumerate(segments, 1):
                _state["progress_current"] = i
                fname = seg.get("file_name", "?")

                if do_v1:
                    from stt_v1 import process_segment_v1
                    _state["stats_v1"]["total"] += 1
                    try:
                        res = process_segment_v1(seg.copy(), v1_filters, v1_polish, api_key=aisha_api_key)
                        # Norm filtri qo'llash
                        if res.get("status") != "filtered" and res.get("transcription"):
                            cleaned, drop = _apply_norm_filters(res["transcription"], norm_filters)
                            if drop:
                                res["status"] = "filtered"
                                res["reason"] = "norm: filtrdan o'tmadi"
                            else:
                                res["transcription"] = cleaned
                        st = res["status"]
                        _state["stats_v1"][st] = _state["stats_v1"].get(st, 0) + 1
                        all_v1.append(res)
                        _state["v_results"].append(res)
                        if fmt_jsonl:
                            _append_jsonl_filtered(res, v1_out_j, selected_cols)
                        _log(f"[V1 {i}/{len(segments)}] {fname} → {st}" +
                             (f" ({res.get('reason','')})" if st == "filtered" else ""))
                    except Exception as e:
                        _log(f"[V1] ❌ {fname}: {e}")

                if do_v2:
                    from stt_v2 import process_segment_v2
                    _state["stats_v2"]["total"] += 1
                    try:
                        res = process_segment_v2(seg.copy(), v2_filters)
                        # Norm filtri qo'llash
                        if res.get("status") != "filtered" and res.get("transcription"):
                            cleaned, drop = _apply_norm_filters(res["transcription"], norm_filters)
                            if drop:
                                res["status"] = "filtered"
                                res["reason"] = "norm: filtrdan o'tmadi"
                            else:
                                res["transcription"] = cleaned
                        st = res["status"]
                        _state["stats_v2"][st] = _state["stats_v2"].get(st, 0) + 1
                        all_v2.append(res)
                        _state["v_results"].append(res)
                        if fmt_jsonl:
                            _append_jsonl_filtered(res, v2_out_j, selected_cols)
                        _log(f"[V2 {i}/{len(segments)}] {fname} → {st}" +
                             (f" ({res.get('reason','')})" if st == "filtered" else ""))
                    except Exception as e:
                        _log(f"[V2] ❌ {fname}: {e}")

            # ── CSV ──────────────────────────────────────────────
            if do_v1 and fmt_csv and all_v1:
                _save_csv_filtered(all_v1, v1_out_c, selected_cols)
            if do_v2 and fmt_csv and all_v2:
                _save_csv_filtered(all_v2, v2_out_c, selected_cols)

            # ── Audio copy — faqat transcription bo'lganlar ──────
            _log(f"💾 Audiolar saqlanmoqda → {audio_out_dir}")
            all_results = (all_v1 if do_v1 else []) + (all_v2 if do_v2 else [])
            audio_count  = 0
            skip_count   = 0
            for res in all_results:
                src    = res.get("file","")
                fn     = res.get("file_name","")
                status = res.get("status","")
                transcription = res.get("transcription","") or ""

                if not src or not fn:
                    continue

                # Filtered yoki bo'sh transcription → audio o'chiriladi
                if status == "filtered" or not transcription.strip():
                    if os.path.exists(src):
                        try: os.remove(src)
                        except: pass
                    skip_count += 1
                    continue

                # Approved/pending — saqlash
                if os.path.exists(src):
                    dst = os.path.join(audio_out_dir, fn)
                    try:
                        shutil.copy2(src, dst)
                        res["file"] = os.path.abspath(dst)
                        audio_count += 1
                    except Exception as e:
                        _log(f"  ⚠️ {fn}: {e}")

            _log(f"✅ {audio_count} ta audio saqlandi, {skip_count} ta o'chirildi (filtered/bo'sh)")

            # .audiodir sidecar
            audio_abs = os.path.abspath(audio_out_dir)
            for p in ([v1_out_j, v1_out_c] if do_v1 else []) + ([v2_out_j, v2_out_c] if do_v2 else []):
                if os.path.exists(p):
                    with open(os.path.splitext(p)[0] + ".audiodir", "w") as f:
                        f.write(audio_abs)

            save_report({"pipeline": pipeline_choice, "source": source_type,
                         "total_segments": len(segments),
                         "v1": _state["stats_v1"], "v2": _state["stats_v2"]})

            out_files = [p for p in [v1_out_j, v1_out_c, v2_out_j, v2_out_c] if os.path.exists(p)]
            _state["output_files"] = out_files
            total = len(all_v1) + len(all_v2)
            notify_name = v1_out_j if do_v1 else v2_out_j

            # HF Push uchun avtomatik to'ldirish
            _state["last_jsonl"]     = (v1_out_j if do_v1 and os.path.exists(v1_out_j)
                                        else v2_out_j if os.path.exists(v2_out_j) else "")
            _state["last_csv"]       = (v1_out_c if do_v1 and os.path.exists(v1_out_c)
                                        else v2_out_c if os.path.exists(v2_out_c) else "")
            _state["last_audio_dir"] = os.path.abspath(audio_out_dir)

            # Fayl hajmlarini ko'rsatish
            for p in out_files:
                size_kb = os.path.getsize(p) / 1024
                _log(f"📄 Saqlandi: {p}  ({size_kb:.1f} KB, {total} ta yozuv)")

            _state["notify"] = (
                f"✅ {date_s}/metadata/{os.path.basename(notify_name)}\n"
                f"🎵 {date_s}/audios/audio_{ts}/\n"
                f"📊 Jami: {total} ta segment"
            )
            _log("🎉 Pipeline tugadi!")

        except Exception as e:
            import traceback
            _log(f"❌ Kritik xato: {e}\n{traceback.format_exc()}")
        finally:
            _state["running"] = False
            _state["done"] = True

    threading.Thread(target=thread_fn, daemon=True).start()


def _apply_norm_filters(text: str, norm: dict) -> tuple:
    """
    Transcription matnini normalizatsiya qiladi.
    Returns: (cleaned_text, filtered: bool)
    filtered=True bo'lsa segment o'chirilsin.
    """
    import re

    if not text or not text.strip():
        return text, True

    t = text

    # 3. Apostrofni to'g'rilash: ʻ ʼ → '
    if norm.get("apostrophe"):
        t = t.replace("ʻ", "'").replace("ʼ", "'").replace("\u02bb", "'").replace("\u2019", "'")

    # 8. Qo'sh bo'shliqlarni o'chirish
    if norm.get("double_space"):
        t = re.sub(r" {2,}", " ", t).strip()

    # 9. JSON artifactlarni tozalash
    if norm.get("clean_json"):
        t = re.sub(r"\{['\"]transcription['\"]\s*:\s*['\"](.+?)['\"]\}", r"\1", t)
        t = re.sub(r"\{.*?\}", "", t).strip()

    # 13. Bracket artifactlarni tozalash
    if norm.get("brackets"):
        t = re.sub(r"\[.*?\]", "", t).strip()

    # 14. HTML teglarni tozalash
    if norm.get("html"):
        t = re.sub(r"<[^>]+>", "", t).strip()

    # 4. Takrorlangan matnni o'chirish
    if norm.get("duplicate"):
        half = len(t) // 2
        if half > 10 and t[:half].strip() == t[half:].strip():
            t = t[:half].strip()

    # 17. Ko'p vergullarni tozalash
    if norm.get("multi_comma"):
        t = re.sub(r",{2,}", ",", t)

    # 16. Singan tirani to'g'rilash
    if norm.get("broken_hyphen"):
        t = re.sub(r"(\w)-\s+(\w)", r"\1-\2", t)

    # 11. Defisni tirega almashtirish
    if norm.get("dash"):
        t = re.sub(r" - ", " — ", t)

    # 10. Uch nuqta → ellipsis
    if norm.get("ellipsis"):
        t = t.replace("...", "…")

    # 6. Qo'shtirnoqlarni to'g'rilash
    if norm.get("quotes"):
        t = t.replace("\u201c", '"').replace("\u201d", '"')
        t = t.replace("\u2018", "'").replace("\u2019", "'")

    # 1. Birinchi harfni katta bilan yozish
    if norm.get("capitalize") and t:
        t = t[0].upper() + t[1:]

    # 7. Gap ichida kichik harfni to'g'rilash
    if norm.get("sentence_case"):
        t = re.sub(r"([.!?]\s+)([a-záéíóúA-Z])", lambda m: m.group(1) + m.group(2).upper(), t)

    # 5. Tinish belgisi qo'shish
    if norm.get("punct") and t and t[-1] not in ".!?…":
        t = t + "."

    # 15. Faqat raqam → filtr
    if norm.get("only_digits") and re.fullmatch(r"[\d\s.,]+", t.strip()):
        return t, True

    # 12. Kirill harflar → filtr
    if norm.get("cyrillic") and re.search(r"[а-яёА-ЯЁ]", t):
        return t, True

    if not t.strip():
        return t, True

    return t, False


def _process_with_ref_text(segment: dict, ref_text: str,
                            filters: dict, polish_opts: dict,
                            pipeline_name: str) -> dict:
    """
    JSON manbaidan kelgan segment uchun:
    reference_text = JSON dagi tayyor matn → to'g'ridan transcription.
    STT ham, Gemini ham chaqirilmaydi — matn allaqachon tayyor.
    Faqat uzunlik va matn filtri qilinadi.
    """
    from filter_text import filter_text_v1
    from config import V1_DURATION_MIN, V1_DURATION_MAX, V1_WORD_MIN, V1_REPEAT_MAX

    result = {
        **segment,
        "pipeline":      pipeline_name,
        "status":        "pending",
        "original_text": ref_text,
        "transcription": ref_text,   # JSON matn = transcription
    }

    # 1. Uzunlik filtri
    duration = segment.get("duration", 0)
    dur_min  = filters.get("duration_min", V1_DURATION_MIN)
    dur_max  = filters.get("duration_max", V1_DURATION_MAX)
    if duration < dur_min:
        return {**result, "status": "filtered", "reason": f"juda qisqa ({duration:.1f}s)"}
    if duration > dur_max:
        return {**result, "status": "filtered", "reason": f"juda uzun ({duration:.1f}s)"}

    # 2. Bo'sh matn tekshiruvi
    if not ref_text or not ref_text.strip():
        return {**result, "status": "filtered", "reason": "bo'sh matn"}

    # 3. Minimal so'z soni
    words = ref_text.strip().split()
    word_min = filters.get("word_min", 2)
    if len(words) < word_min:
        return {**result, "status": "filtered", "reason": f"kam so'z ({len(words)})"}

    # ✅ Filtrdan o'tdi — approved
    result["status"] = "approved"
    return result


def _append_jsonl_filtered(entry: dict, path: str, selected_cols: list):
    # Filtered yoki bo'sh transcription — yozmaymiz
    if entry.get("status") == "filtered":
        return
    transcription = entry.get("transcription", "") or ""
    if not transcription.strip():
        return
    row = {k: (entry.get(k) if entry.get(k) is not None else "") for k in selected_cols}
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _save_csv_filtered(entries: list, path: str, selected_cols: list):
    import csv
    # Faqat transcription bo'lgan va filtered bo'lmagan yozuvlar
    clean = [
        e for e in entries
        if e.get("status") != "filtered"
        and (e.get("transcription") or "").strip()
    ]
    if not clean:
        return
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=selected_cols, extrasaction="ignore")
        writer.writeheader()
        for e in clean:
            writer.writerow({k: e.get(k, "") for k in selected_cols})


# ═══════════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════════

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        if request.form.get('password') == ACCESS_PASSWORD:
            session['logged_in'] = True
            return redirect('/')
        error = "Parol noto\u02bcg\u02bcri!"
    logo = "data:image/png;base64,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"
    err_html = f"<div class=\'err\'>&#9888; {error}</div>" if error else ""
    return f"""<!DOCTYPE html>
<html lang="uz">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AIsha Pipeline — Kirish</title>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{
    min-height:100vh;
    font-family:'Syne',sans-serif;
    display:flex;align-items:center;justify-content:center;
    background:#0E0F1A;
    background-image:
      radial-gradient(ellipse 80% 60% at 20% 0%,rgba(79,99,240,.18) 0%,transparent 55%),
      radial-gradient(ellipse 60% 70% at 85% 95%,rgba(120,80,255,.12) 0%,transparent 55%);
  }}
  body::before{{
    content:'';position:fixed;inset:0;pointer-events:none;
    background-image:radial-gradient(circle,rgba(255,255,255,.04) 1px,transparent 1px);
    background-size:28px 28px;
  }}
  .card{{
    position:relative;z-index:1;
    background:rgba(255,255,255,.05);
    border:1px solid rgba(255,255,255,.1);
    backdrop-filter:blur(20px);
    border-radius:20px;
    padding:44px 40px;
    width:100%;max-width:400px;
    box-shadow:0 8px 40px rgba(0,0,0,.4);
  }}
  .logo-wrap{{display:flex;flex-direction:column;align-items:center;margin-bottom:32px;gap:12px;}}
  .logo-wrap img{{width:64px;height:64px;border-radius:16px;
    box-shadow:0 0 0 2px rgba(79,99,240,.4),0 4px 20px rgba(79,99,240,.35);}}
  .brand{{font-size:1.5rem;font-weight:800;color:#fff;letter-spacing:-.02em;}}
  .brand span{{color:#4F63F0;}}
  .subtitle{{font-size:.78rem;color:rgba(255,255,255,.4);letter-spacing:.08em;text-transform:uppercase;}}
  label{{display:block;font-size:.68rem;font-weight:700;color:rgba(255,255,255,.45);
    text-transform:uppercase;letter-spacing:.08em;margin-bottom:7px;}}
  .input-wrap{{position:relative;margin-bottom:20px;}}
  input[type=password]{{
    width:100%;padding:12px 16px;
    background:rgba(255,255,255,.07);
    border:1.5px solid rgba(255,255,255,.12);
    border-radius:10px;
    color:#fff;font-family:'Syne',sans-serif;font-size:.9rem;
    outline:none;transition:.18s;
    caret-color:#4F63F0;
  }}
  input[type=password]:focus{{border-color:#4F63F0;box-shadow:0 0 0 3px rgba(79,99,240,.18);background:rgba(255,255,255,.1);}}
  input[type=password]::placeholder{{color:rgba(255,255,255,.25);}}
  button{{
    width:100%;padding:13px;
    background:linear-gradient(135deg,#3B4FD8,#4F63F0);
    color:#fff;border:none;border-radius:10px;
    font-family:'Syne',sans-serif;font-size:.88rem;font-weight:700;
    letter-spacing:.05em;cursor:pointer;
    box-shadow:0 4px 18px rgba(79,99,240,.35);
    transition:all .18s;
  }}
  button:hover{{transform:translateY(-1px);box-shadow:0 6px 24px rgba(79,99,240,.5);}}
  button:active{{transform:translateY(0);}}
  .err{{margin-top:14px;padding:10px 14px;
    background:rgba(196,32,60,.12);border:1px solid rgba(196,32,60,.3);
    border-radius:8px;color:#ff6b85;font-size:.78rem;text-align:center;}}
</style>
</head>
<body>
<div class="card">
  <div class="logo-wrap">
    <img src="{logo}" alt="AIsha">
    <div>
      <div class="brand"><span>AI</span>sha Pipeline</div>
      <div class="subtitle" style="text-align:center;margin-top:4px;">Speech Dataset Tool</div>
    </div>
  </div>
  <form method="post">
    <label>Parol</label>
    <div class="input-wrap">
      <input type="password" name="password" placeholder="Parolni kiriting..." autofocus>
    </div>
    <button type="submit">Tizimga kirish &rarr;</button>
    {err_html}
  </form>
</div>
</body>
</html>"""



@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')

@app.before_request
def require_login():
    if request.endpoint in ('login', 'static'):
        return
    if not session.get('logged_in'):
        return redirect('/login')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/start', methods=['POST'])
def api_start():
    if _state["running"]:
        return jsonify({"error": "Pipeline allaqachon ishlayapti"}), 400

    params = {}
    for key in request.form:
        val = request.form[key]
        if val == 'true':   val = True
        elif val == 'false': val = False
        else:
            try:
                val = float(val) if '.' in str(val) else int(val)
            except Exception:
                pass
        params[key] = val

    if 'selected_cols' in request.form:
        try:
            params['selected_cols'] = json.loads(request.form['selected_cols'])
        except Exception:
            params['selected_cols'] = ["file_name","transcription","duration","source","status","reason","source_url"]

    json_file_path = None
    if 'json_file' in request.files:
        f = request.files['json_file']
        if f and f.filename:
            save_path = os.path.join(UPLOAD_TMP, f.filename)
            f.save(save_path)
            json_file_path = save_path

    _run_pipeline(params, json_file_path)
    return jsonify({"status": "started"})


@app.route('/api/progress')
def api_progress():
    files_info = []
    for p in _state.get("output_files", []):
        if os.path.exists(p):
            size = os.path.getsize(p)
            files_info.append({"path": p, "name": os.path.basename(p),
                                "size": f"{size/1024:.1f} KB"})
    if not files_info and os.path.exists(OUTPUT_DIR):
        for root, dirs, fnames in os.walk(OUTPUT_DIR):
            for fn in sorted(fnames):
                if fn.endswith((".jsonl",".csv")) and not fn.endswith(".audiodir"):
                    p = os.path.join(root, fn)
                    size = os.path.getsize(p)
                    files_info.append({"path": p, "name": fn, "size": f"{size/1024:.1f} KB"})

    cur   = _state.get("progress_current", 0)
    total = _state.get("progress_total", 0)
    pct   = round(cur / total * 100) if total > 0 else (100 if _state["done"] else 0)

    return jsonify({
        "log":           "\n".join(_state["log"][-60:]),
        "stats_v1":      _state["stats_v1"],
        "stats_v2":      _state["stats_v2"],
        "notify":        _state.get("notify",""),
        "files":         files_info,
        "running":       _state["running"],
        "done":          _state["done"],
        "review_total":  len(_state.get("v_results",[])),
        "last_jsonl":    _state.get("last_jsonl",""),
        "last_csv":      _state.get("last_csv",""),
        "last_audio_dir":_state.get("last_audio_dir",""),
        "progress_pct":  pct,
        "progress_cur":  cur,
        "progress_total":total,
        "progress_stage":_state.get("progress_stage",""),
    })


@app.route('/api/review')
def api_review():
    direction = int(request.args.get("dir", 0))
    results = _state.get("v_results", [])
    if not results:
        return jsonify({"error": "Natijalar yo'q"}), 404
    idx = max(0, min(_state.get("v_review_idx", 0) + direction, len(results) - 1))
    _state["v_review_idx"] = idx
    item = results[idx]
    audio_path = item.get("file", "")
    audio_url = f"/api/audio?file={audio_path}" if audio_path and os.path.exists(audio_path) else None
    meta = {k: item[k] for k in ["file_name","status","reason","duration","snr_score",
                                   "silence_ratio","source","pipeline"] if item.get(k) not in (None, "")}
    return jsonify({
        "idx": idx + 1, "total": len(results),
        "transcription": item.get("transcription") or item.get("text") or "",
        "audio_url": audio_url, "file_name": item.get("file_name",""), "meta": meta,
    })


@app.route('/api/audio')
def api_audio():
    file_path = request.args.get("file","")
    if not file_path or not os.path.exists(file_path): abort(404)
    abs_path = os.path.abspath(file_path)
    cwd = os.path.abspath(".")
    if not abs_path.startswith(cwd): abort(403)
    return send_file(abs_path, mimetype="audio/wav")


@app.route('/api/download')
def api_download():
    file_path = request.args.get("file","")
    if not file_path or not os.path.exists(file_path): abort(404)
    abs_path = os.path.abspath(file_path)
    if not abs_path.startswith(os.path.abspath(".")): abort(403)
    return send_file(abs_path, as_attachment=True, download_name=os.path.basename(abs_path))


@app.route('/api/zip', methods=['POST'])
def api_zip():
    # Oxirgi pipeline audio papkasini ZIP qilish
    audio_dir = request.json.get("audio_dir", "") if request.is_json else ""
    wav_files = []
    if audio_dir and os.path.exists(audio_dir):
        for fn in sorted(os.listdir(audio_dir)):
            if fn.lower().endswith(".wav"):
                wav_files.append(os.path.join(audio_dir, fn))
    if not wav_files:
        for root, dirs, files in os.walk(OUTPUT_DIR):
            for fn in files:
                if fn.lower().endswith(".wav"):
                    wav_files.append(os.path.join(root, fn))
    if not wav_files and os.path.exists(SEGMENTS_DIR):
        wav_files = [os.path.join(SEGMENTS_DIR,f) for f in os.listdir(SEGMENTS_DIR)
                     if f.lower().endswith(".wav")]
    if not wav_files:
        return jsonify({"error": "Audio fayl topilmadi"}), 404
    zip_path = os.path.join(OUTPUT_DIR, f"audio_{int(time.time())}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in wav_files:
            zf.write(f, os.path.basename(f))
    size_mb = round(os.path.getsize(zip_path)/1024/1024, 1)
    return jsonify({"path": zip_path, "count": len(wav_files),
                    "size_mb": size_mb,
                    "name": os.path.basename(zip_path),
                    "download_url": f"/api/download?file={zip_path}"})


@app.route('/api/delete', methods=['POST'])
def api_delete():
    """Fayl yoki papkani o'chirish."""
    data = request.json or {}
    path = data.get("path", "")
    if not path:
        return jsonify({"error": "path berilmagan"}), 400
    abs_path = os.path.abspath(path)
    cwd = os.path.abspath(".")
    if not abs_path.startswith(cwd):
        return jsonify({"error": "Ruxsat yo'q"}), 403
    try:
        if os.path.isfile(abs_path):
            os.remove(abs_path)
            # .audiodir sidecar ham o'chirish
            sidecar = os.path.splitext(abs_path)[0] + ".audiodir"
            if os.path.exists(sidecar):
                os.remove(sidecar)
        elif os.path.isdir(abs_path):
            shutil.rmtree(abs_path)
        return jsonify({"ok": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/audio-zips')
def api_audio_zips():
    """outputs/ ichidagi barcha ZIP fayllar ro'yxati."""
    zips = []
    if os.path.exists(OUTPUT_DIR):
        for root, dirs, files in os.walk(OUTPUT_DIR):
            for fn in sorted(files):
                if fn.lower().endswith(".zip"):
                    p = os.path.join(root, fn)
                    size = os.path.getsize(p)
                    zips.append({
                        "path": p,
                        "name": fn,
                        "size": f"{size/1024/1024:.1f} MB" if size > 1024*1024 else f"{size/1024:.1f} KB"
                    })
    return jsonify(zips)



@app.route('/api/hf/upload', methods=['POST'])
def api_hf_upload():
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files['file']
    if not f.filename:
        return jsonify({"error": "No filename"}), 400
    save_path = os.path.join(UPLOAD_TMP, f.filename)
    f.save(save_path)
    return jsonify({"path": save_path, "name": f.filename})


@app.route('/api/hf/push', methods=['POST'])
def api_hf_push():
    data = request.json or {}
    try:
        from hf_pusher import push_jsonl, push_csv
        fn = push_jsonl if data.get("mode","jsonl") == "jsonl" else push_csv
        result = fn(data.get("token",""), data.get("org",""), data.get("repo",""),
                    data.get("file_path",""), data.get("audio_dir",""), data.get("private",True))
        return jsonify({"result": result})
    except Exception as e:
        return jsonify({"result": f"❌ Xato: {e}"}), 500


@app.route('/api/audiodir')
def api_audiodir():
    fpath = request.args.get("file","")
    if not fpath: return jsonify({"dir": ""})
    sidecar = os.path.splitext(fpath)[0] + ".audiodir"
    return jsonify({"dir": open(sidecar).read().strip() if os.path.exists(sidecar) else ""})


@app.route('/api/outputs/list')
def api_outputs_list():
    files = []
    if os.path.exists(OUTPUT_DIR):
        for root, dirs, fnames in os.walk(OUTPUT_DIR):
            for fn in sorted(fnames):
                if fn.endswith((".jsonl",".csv")) and not fn.endswith(".audiodir"):
                    files.append({"path": os.path.join(root, fn), "name": fn})
    return jsonify(files)


# ═══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    # Kill existing port 7861 on Windows
    import platform
    if platform.system() == "Windows":
        import subprocess
        try:
            out = subprocess.check_output('netstat -ano | findstr :7861', shell=True).decode()
            for line in out.strip().split('\n'):
                if 'LISTENING' in line:
                    pid = line.strip().split()[-1]
                    subprocess.call(['taskkill','/F','/PID',pid],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    print("\n" + "="*52)
    print("  🤖 AIsha Pipeline — Flask Interface")
    print("  👉 http://127.0.0.1:7861")
    print("="*52 + "\n")
    app.run(host='0.0.0.0', port=7861, debug=False, threaded=True)
