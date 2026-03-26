# AIsha Pipeline

Audio dataset yaratish pipeline — Flask + Docker

---

## Papka tuzilishi

```
pipline/
├── app.py                  ← asosiy server (bu ishga tushiriladi)
├── templates/
│   └── index.html          ← web interfeys
├── requirements.txt        ← Python kutubxonalar
├── Dockerfile              ← Docker image
├── docker-compose.yml      ← Docker Compose
├── .env.example            ← API key namuna
│
├── config.py
├── audio_utils.py
├── downloader.py
├── exporter.py
├── filter_audio.py
├── filter_text.py
├── gemini_utils.py
├── hf_pusher.py
├── json_processor.py
├── stt_v1.py
├── stt_v2.py
│
├── outputs/                ← natija fayllar (auto yaratiladi)
├── downloads/              ← yuklab olingan audiolar
└── segments/               ← qirqilgan segmentlar
```

---

## 1-yo'l: Local (Windows, venv)

### O'rnatish (bir marta)
```bash
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Ishga tushirish
```bash
.venv\Scripts\python.exe app.py
```

Brauzerda: **http://127.0.0.1:7861**

---

## 2-yo'l: Docker (tavsiya etiladi)

### O'rnatish (bir marta)
```bash
# Docker Desktop o'rnatilgan bo'lishi kerak
docker compose up --build
```

### Keyingi safar
```bash
docker compose up
```

### To'xtatish
```bash
docker compose down
```

Brauzerda: **http://localhost:7861**

### API keylar (Docker uchun)
`.env.example` faylni `.env` ga nusxa oling va keylarni yozing:
```bash
copy .env.example .env
# .env faylni oching va keylarni to'ldiring
```

---

## Muhim eslatmalar

- `outputs/` papkasi Docker ichida ham host mashinada saqlanadi
- API keylarni UI da ham kiritish mumkin (har session)
- `gradio` kutubxonasi endi **kerak emas**
