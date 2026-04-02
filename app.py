"""EE471 Part 2 — Speech to text (Azure Speech)."""
import os
import uuid
from pathlib import Path

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv
from flask import Flask, render_template, request

load_dotenv()

app = Flask(__name__)
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


def _speech_config():
    key = os.environ.get("SPEECH_KEY")
    region = os.environ.get("SPEECH_REGION")
    if not key or not region:
        raise RuntimeError("Set SPEECH_KEY and SPEECH_REGION in .env")
    return speechsdk.SpeechConfig(subscription=key, region=region)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stt", methods=["POST"])
def speech_to_text():
    if "audio" not in request.files:
        return {"ok": False, "error": "No audio file."}, 400
    f = request.files["audio"]
    if not f.filename:
        return {"ok": False, "error": "Empty filename."}, 400

    ext = Path(f.filename).suffix.lower() or ".wav"
    if ext not in (".wav", ".mp3", ".ogg", ".webm"):
        ext = ".wav"
    save_path = UPLOAD_DIR / f"up_{uuid.uuid4().hex}{ext}"
    f.save(save_path)

    try:
        cfg = _speech_config()
        cfg.speech_recognition_language = "en-US"
        audio_cfg = speechsdk.audio.AudioConfig(filename=str(save_path))
        recognizer = speechsdk.SpeechRecognizer(
            speech_config=cfg, audio_config=audio_cfg
        )
        result = recognizer.recognize_once_async().get()
        try:
            save_path.unlink(missing_ok=True)
        except OSError:
            pass
        if result.reason == speechsdk.ResultReason.RecognizedSpeech:
            return {"ok": True, "text": result.text}
        if result.reason == speechsdk.ResultReason.NoMatch:
            return {"ok": False, "error": "Could not recognize speech in the file."}
        err = (
            result.cancellation_details.error_details
            if result.cancellation_details
            else "Recognition failed"
        )
        return {"ok": False, "error": err}, 500
    except RuntimeError as e:
        return {"ok": False, "error": str(e)}, 500
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)}, 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
