"""EE471 Speech Studio — Azure Speech (text-to-speech + speech-to-text)."""
import os
import uuid
from pathlib import Path

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv
from flask import Flask, render_template, request, send_file, url_for

load_dotenv()

app = Flask(__name__)
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
UPLOAD_DIR = Path(__file__).resolve().parent / "uploads"
OUTPUT_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)


def _speech_config():
    key = os.environ.get("SPEECH_KEY")
    region = os.environ.get("SPEECH_REGION")
    if not key or not region:
        raise RuntimeError("Set SPEECH_KEY and SPEECH_REGION in .env")
    return speechsdk.SpeechConfig(subscription=key, region=region)


def _translation_config(source_lang: str, target_lang: str):
    key = os.environ.get("SPEECH_KEY")
    region = os.environ.get("SPEECH_REGION")
    if not key or not region:
        raise RuntimeError("Set SPEECH_KEY and SPEECH_REGION in .env")
    tcfg = speechsdk.translation.SpeechTranslationConfig(
        subscription=key, region=region
    )
    tcfg.speech_recognition_language = source_lang
    tcfg.add_target_language(target_lang)
    return tcfg


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/tts", methods=["POST"])
def text_to_speech():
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


@app.route("/api/stt", methods=["POST"])
def speech_to_text():
    if "audio" not in request.files:
        return {"ok": False, "error": "No audio file."}, 400
    f = request.files["audio"]
    if not f.filename:
        return {"ok": False, "error": "Empty filename."}, 400

    lang = (request.form.get("lang") or "en-US").strip()
    ext = Path(f.filename).suffix.lower() or ".wav"
    if ext not in (".wav", ".mp3", ".ogg", ".webm"):
        ext = ".wav"
    save_path = UPLOAD_DIR / f"up_{uuid.uuid4().hex}{ext}"
    f.save(save_path)

    try:
        cfg = _speech_config()
        cfg.speech_recognition_language = lang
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


@app.route("/api/speech-translate", methods=["POST"])
def speech_translate():
    """Optional Part 4: speech → translated text (file upload)."""
    if "audio" not in request.files:
        return {"ok": False, "error": "No audio file."}, 400
    f = request.files["audio"]
    if not f.filename:
        return {"ok": False, "error": "Empty filename."}, 400

    source = (request.form.get("source_lang") or "en-US").strip()
    target = (request.form.get("target_lang") or "tr").strip()
    ext = Path(f.filename).suffix.lower() or ".wav"
    if ext not in (".wav", ".mp3", ".ogg", ".webm"):
        ext = ".wav"
    save_path = UPLOAD_DIR / f"trl_{uuid.uuid4().hex}{ext}"
    f.save(save_path)

    try:
        tcfg = _translation_config(source, target)
        audio_cfg = speechsdk.audio.AudioConfig(filename=str(save_path))
        recognizer = speechsdk.translation.TranslationRecognizer(
            translation_config=tcfg, audio_config=audio_cfg
        )
        result = recognizer.recognize_once_async().get()
        try:
            save_path.unlink(missing_ok=True)
        except OSError:
            pass
        if result.reason == speechsdk.ResultReason.TranslatedSpeech:
            text = result.translations.get(target, "")
            return {"ok": True, "text": text, "language": target}
        if result.reason == speechsdk.ResultReason.NoMatch:
            return {"ok": False, "error": "Could not translate speech in the file."}
        err = (
            result.cancellation_details.error_details
            if result.cancellation_details
            else "Translation failed"
        )
        return {"ok": False, "error": err}, 500
    except RuntimeError as e:
        return {"ok": False, "error": str(e)}, 500
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)}, 500


@app.route("/api/pronunciation", methods=["POST"])
def pronunciation_assessment():
    """Optional Part 4: score pronunciation against reference text."""
    if "audio" not in request.files:
        return {"ok": False, "error": "No audio file."}, 400
    f = request.files["audio"]
    ref = (request.form.get("reference") or "").strip()
    lang = (request.form.get("lang") or "en-US").strip()
    if not f.filename or not ref:
        return {"ok": False, "error": "Audio and reference text are required."}, 400

    ext = Path(f.filename).suffix.lower() or ".wav"
    if ext not in (".wav", ".mp3", ".ogg", ".webm"):
        ext = ".wav"
    save_path = UPLOAD_DIR / f"pron_{uuid.uuid4().hex}{ext}"
    f.save(save_path)

    try:
        cfg = _speech_config()
        cfg.speech_recognition_language = lang
        audio_cfg = speechsdk.audio.AudioConfig(filename=str(save_path))
        recognizer = speechsdk.SpeechRecognizer(
            speech_config=cfg, audio_config=audio_cfg
        )
        pa = speechsdk.PronunciationAssessmentConfig(
            reference_text=ref,
            grading_system=speechsdk.PronunciationAssessmentGradingSystem.HundredMark,
            granularity=speechsdk.PronunciationAssessmentGranularity.Phoneme,
            enable_miscue=True,
        )
        pa.apply_to(recognizer)
        result = recognizer.recognize_once_async().get()
        try:
            save_path.unlink(missing_ok=True)
        except OSError:
            pass
        if result.reason != speechsdk.ResultReason.RecognizedSpeech:
            err = (
                result.cancellation_details.error_details
                if result.cancellation_details
                else "Assessment failed"
            )
            return {"ok": False, "error": err}, 500
        pa_result = speechsdk.PronunciationAssessmentResult(result)
        return {
            "ok": True,
            "accuracy": round(pa_result.accuracy_score, 1),
            "fluency": round(pa_result.fluency_score, 1),
            "completeness": round(pa_result.completeness_score, 1),
            "pronunciation": round(pa_result.pronunciation_score, 1),
        }
    except RuntimeError as e:
        return {"ok": False, "error": str(e)}, 500
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)}, 500


@app.route("/api/diarization-note", methods=["GET"])
def diarization_note():
    """
    Optional Part 4: true speaker diarization for arbitrary recordings is
    typically done with Azure Batch Transcription (async job) or the
    ConversationTranscriber for live sessions — not exposed here as a single
    file shortcut. Front-end can record and stream to a future WebSocket
    endpoint using ConversationTranscriber.
    """
    return {
        "ok": True,
        "message": (
            "Production diarization: use Azure Speech batch transcription "
            "with diarization enabled, or ConversationTranscriber for "
            "real-time meetings."
        ),
    }


@app.route("/audio/<path:name>")
def serve_audio(name):
    path = OUTPUT_DIR / name
    if not path.is_file() or path.parent != OUTPUT_DIR:
        return "Not found", 404
    return send_file(path, mimetype="audio/wav")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
