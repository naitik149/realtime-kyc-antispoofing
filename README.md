# Real-Time Video KYC Face Anti-Spoofing & Identity Audit Engine

A privacy-first, on-device KYC web application built with **FastAPI**, **Streamlit (`streamlit-webrtc`)**, **ONNX Runtime (INT8)**, **EasyOCR**, and **Ollama**.

## Features
- **Live Liveness & Anti-Spoofing (>30 FPS CPU):** Uses `MiniFASNetV2-SE` INT8 ONNX (`models/liveness_model.onnx` from [facenox/face-antispoof-onnx](https://github.com/facenox/face-antispoof-onnx)) paired with quantized YuNet face detection (`models/detector_quantized.onnx`). Draws **Green ("Live Human")** and **Red ("Presentation Attack/Spoof Detected")** bounding boxes in real time across desktop and mobile browsers.
- **User Auth + Email & Phone OTP:** SQLite (`data/users.db`), salted PBKDF2 passwords, HMAC-signed bearer tokens, 6-digit Email + Phone OTPs (SMTP + Twilio). OTPs are stored only as keyed hashes, expire in 10 min, allow 5 attempts, and have a resend cooldown. OTPs are **never** returned by the API unless you opt in with `KYC_DEV_OTP_PREVIEW=1` (local dev only).
- **Multi-Document ID OCR:** Extracts Document Type, Name, Date of Birth, and ID Number from **Passport**, **Driver's Licence**, **Aadhaar Card**, **PAN Card**, **Voter ID**, and **Student ID** via EasyOCR.
- **Face-to-ID matching:** the live face is compared with the photo on the ID using on-device OpenCV SFace (`models/face_recognition_sface.onnx`).
- **Local SLM Compliance Cross-Audit:** a deterministic rule engine decides (liveness, face match, ID checksum/format, 18+, strict name match, duplicate-ID). The local **Ollama** SLM (`qwen2.5:1.5b` / `phi3:mini`) writes the explanation and may only *downgrade* an approval to manual review. It never supplies facts and never sees names, DOBs or full ID numbers.
- **Tamper-Evident Audit Trail & Reports:** SHA-256 hash-chained records in `data/audit.log` plus downloadable `.json`/`.txt` reports. Logs hold only a **masked ID number (last 4)**, **birth year**, and a pseudonymous user reference. Users see only their own records (admins via `ADMIN_EMAILS`).

## Security model
- Every `/kyc/*` endpoint needs a signed-in, OTP-verified user.
- Liveness is computed **on the server** from uploaded frames (worst of up to 8 frames; exactly one face required). Clients cannot submit a score.
- ID fields come from the **server's own OCR run** and are read-only in the UI. `/kyc/verify` only receives single-use handles (`liveness_token`, `scan_id`) that expire in minutes and are deleted after use.
- Name is compared with the **registered account name**, not a name typed into the request.

## Viewing users (admin)
```bash
python scripts/view_users.py            # name, email, phone, verified?
python scripts/view_users.py --csv users.csv
python scripts/view_users.py --kyc      # KYC outcomes (IDs masked)
```
This is personal data; keep exports private and out of git.

## Tests
```bash
python -m unittest tests.test_api -v
# optional real-image test:
KYC_TEST_FACE_IMAGE=/path/to/face.jpg python -m unittest tests.test_api -v
```

## Quick Start (Local)

1. **Pull a local SLM in Ollama** (optional but recommended for SLM reasoning):
   ```powershell
   ollama pull qwen2.5:1.5b
   # or: ollama pull phi3:mini
   ```

2. **Configure environment (optional for SMTP/Twilio):**
   ```powershell
   Copy-Item .env.example .env
   ```
   For real verification messages, set all SMTP values (for example, a Gmail address and an
   [App Password](https://support.google.com/accounts/answer/185833)) and all Twilio values in `.env`.
   With Brevo, set `SMTP_HOST=smtp-relay.brevo.com`, use the SMTP Login and a newly generated SMTP Key,
   and set `SMTP_FROM_EMAIL` to the sender address verified in Brevo. The SMTP login and verified sender
   may be different.
   For a presentation using only real email verification, set `KYC_REQUIRE_PHONE_OTP=0`; the app will
   not request or send an SMS OTP. Keep the default `1` for two-factor production onboarding.
   Keep `KYC_DEV_OTP_PREVIEW=0`: verification codes are never displayed in the UI. If either
   provider is missing or fails, the app reports the failed channel without revealing a code.

3. **Start the FastAPI backend (Terminal 1):**
   ```powershell
   cd kyc-webapp
   uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

4. **Start the Streamlit UI (Terminal 2):**
   ```powershell
   cd kyc-webapp
   streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0
   ```

Open `http://localhost:8501` on your laptop browser (or your LAN IP from a mobile browser on the same Wi-Fi network; note mobile browsers require HTTPS or `localhost` for camera permissions).

## Training / Fine-Tuning
- [training/train_liveness.ipynb](training/train_liveness.ipynb) fine-tunes on NUAA (`aleksandrpikul222/nuaaaa`) on a Colab T4. Crops are cached once, checkpoints go to Google Drive every epoch and training auto-resumes, so a disconnect no longer loses progress. It reports accuracy/APCER/BPCER vs the existing model and only exports if you beat the baseline.

## Deployment Configs
- **Docker (Render / Railway / VPS):** `docker compose -f docker/docker-compose.yml up --build` (torch is installed because EasyOCR requires it). Set a real `JWT_SECRET`, SMTP/Twilio credentials, and keep `KYC_DEV_OTP_PREVIEW=0`.
- **Vercel:** `vercel/vercel.json` is **not** a working deployment target for this app (EasyOCR/torch and the ONNX models exceed serverless limits, and the Streamlit WebRTC UI needs a long-lived server). Use Docker/a VPS.
- Browsers only allow camera access on HTTPS or `localhost`; put a TLS reverse proxy in front for phone use.
