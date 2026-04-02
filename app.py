"""EE471 Part 1 — Text to speech (Azure Speech)."""
import os
import uuid
from pathlib import Path

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv
from flask import Flask, render_template, send_file, url_for

load_dotenv()

app = Flask(__name__)
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


def _speech_config():
    key = os.environ.get("SPEECH_KEY")
    region = os.environ.get("SPEECH_REGION")
    if not key or not region:
        raise RuntimeError("Set SPEECH_KEY and SPEECH_REGION in .env")
    cfg = speechsdk.SpeechConfig(subscription=key, region=region)
    return cfg


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/tts", methods=["POST"])
def text_to_speech():
    from flask import request

    text = (request.form.get("text") or "").strip()
    voice = request.form.get("voice") or "en-US-JennyNeural"
    if not text:
        return {"ok": False, "error": "Enter some text."}, 400

    out_name = f"tts_{uuid.uuid4().hex}.wav"
    out_path = OUTPUT_DIR / out_name

    try:
        cfg = _speech_config()
        cfg.speech_synthesis_voice_name = voice
        audio_cfg = speechsdk.audio.AudioOutputConfig(filename=str(out_path))
        synth = speechsdk.SpeechSynthesizer(
            speech_config=cfg, audio_config=audio_cfg
        )
        result = synth.speak_text_async(text).get()
        if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
            err = (
                result.cancellation_details.error_details
                if result.cancellation_details
                else "Synthesis failed"
            )
            return {"ok": False, "error": err}, 500
        return {
            "ok": True,
            "audio_url": url_for("serve_audio", name=out_name),
        }
    except RuntimeError as e:
        return {"ok": False, "error": str(e)}, 500
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)}, 500


@app.route("/audio/<path:name>")
def serve_audio(name):
    path = OUTPUT_DIR / name
    if not path.is_file() or path.parent != OUTPUT_DIR:
        return "Not found", 404
    return send_file(path, mimetype="audio/wav")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
