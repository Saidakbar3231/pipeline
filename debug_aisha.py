"""
debug_aisha.py — AIsha API ni to'g'ridan test qilish
Ishga tushirish: python debug_aisha.py
"""

import requests
import time
import os
import sys

API_KEY = "0WBWhtpJ.gLtQQgPZDC0oLIUjUF86QOTsKzS1dwzN"  # o'zingiznikini kiriting
POST_URL = "https://back.aisha.group/api/v2/stt/post/"
GET_URL  = "https://back.aisha.group/api/v2/stt/get/"

# Test uchun birinchi segment faylini topamiz
def find_test_wav():
    for root, dirs, files in os.walk("outputs"):
        for f in files:
            if f.endswith(".wav"):
                return os.path.join(root, f)
    for root, dirs, files in os.walk("segments"):
        for f in files:
            if f.endswith(".wav"):
                return os.path.join(root, f)
    return None

wav_file = find_test_wav()
if not wav_file:
    print("❌ WAV fayl topilmadi! Avval pipeline ishga tushiring.")
    sys.exit(1)

print(f"✅ Test fayl: {wav_file}")
print(f"   Hajmi: {os.path.getsize(wav_file)/1024:.1f} KB")
print()

# ── 1. SUBMIT ────────────────────────────────────────────────
print("📤 Audio yuborilmoqda...")
headers = {"x-api-key": API_KEY}

with open(wav_file, "rb") as f:
    files = {"audio": (os.path.basename(wav_file), f, "audio/wav")}
    data  = {
        "title": os.path.basename(wav_file),
        "has_diarization": "false",
        "language": "uz",
    }
    r = requests.post(POST_URL, headers=headers, files=files, data=data, timeout=60)

print(f"   Status code: {r.status_code}")
print(f"   Javob (to'liq): {r.text[:500]}")
print()

if r.status_code != 200:
    print("❌ POST xato!")
    sys.exit(1)

result = r.json()
print(f"   JSON javob: {result}")
print()

# job_id ni barcha mumkin bo'lgan joylarda qidirish
job_id = None
for key in ["id", "job_id", "task_id", "uuid", "request_id"]:
    if key in result:
        job_id = result[key]
        print(f"✅ job_id topildi: '{key}' = {job_id}")
        break

if not job_id and "data" in result:
    for key in ["id", "job_id", "task_id", "uuid"]:
        if key in result.get("data", {}):
            job_id = result["data"][key]
            print(f"✅ job_id topildi: 'data.{key}' = {job_id}")
            break

if not job_id:
    print("❌ job_id topilmadi!")
    print("   Barcha kalitlar:", list(result.keys()))
    sys.exit(1)

print()

# ── 2. POLLING ───────────────────────────────────────────────
print(f"⏳ Natija kutilmoqda (job_id={job_id})...")
url = f"{GET_URL}{job_id}/"

for attempt in range(20):
    time.sleep(3)
    r2 = requests.get(url, headers=headers, timeout=30)
    print(f"   [{attempt+1}] status_code={r2.status_code}  javob={r2.text[:300]}")

    if r2.status_code == 200:
        d = r2.json()
        status = (d.get("status") or d.get("data", {}).get("status") or "").lower()
        print(f"        status='{status}'")

        if status in ("completed", "done", "finished", "success"):
            text = (d.get("text") or d.get("transcription") or
                    d.get("data", {}).get("text") or
                    d.get("data", {}).get("transcription") or "")
            print()
            print(f"🎉 NATIJA: '{text}'")
            break
        elif status in ("failed", "error"):
            print("❌ API xato qaytardi")
            break
    print()
else:
    print("⏰ Timeout — 60 sekundda natija kelmadi")
