"""Step 3 - Transcription: what each speaker said.

Models to choose from (--model):
    whisper    Whisper medium on this computer (the default)
    scribe     ElevenLabs Scribe v2 Medical in the cloud, tuned for clinical audio; key terms (e.g. medicine
               names) help it spell them (needs ELEVENLABS_API_KEY; the audio is sent to ElevenLabs)
    sarvam     Sarvam saaras:v4 in the cloud, for Indian languages and English, code-mixed output: English words
               in English letters, Telugu (and other Indian) words in their own script
    sarvam-en  the same, translated to English (best for Telugu: the medical-terms model reads English only)
               With either Sarvam choice the other version is fetched too, so the website can show the
               transcript in English and in the original language; the chosen version is the one used later.
               Sarvam needs SARVAM_API_KEY; the audio is sent to Sarvam, one request per turn (at most 28 s;
               longer turns are cut at their quietest moment). It gives no word times, so each word's time is
               spread evenly over its piece.
Either way, the words are given to the speakers found by Step 1, whichever model Step 1 used.

Input : data/<id>/audio_16k.wav (or audio_clean_16k.wav from Step 0), diarization_exclusive.rttm, turns.csv
Output: data/<id>/whisper.json     Whisper's result with the time of every word (reused next time)
        data/<id>/transcript_info.json   which model wrote the transcript, its language, and the versions
                                   saved (english / original) with the one used by the next steps
        data/<id>/elevenlabs_scribe.json   (scribe) Scribe's answer (shared with Steps 1 and 2, reused)
        data/<id>/words.csv        one row per word: start, end, the model's confidence, speaker, turn
        data/<id>/transcript.csv   one row per turn: turn, speaker, start, end, number of words, text
        data/<id>/transcript.txt   the same, easy to read

Whisper medium (openai-whisper, ~/.cache/whisper/medium.pt) runs once on the whole recording with word
times. Each word is given to the speaker who is talking at the middle of the word (Step 1's
one-speaker-at-a-time output), and then to that speaker's turn.

Run (from the "speaker identification-Latest" folder):
    python 03_transcription/transcribe.py                  # every recording in recordings.csv
    python 03_transcription/transcribe.py --model scribe --keyterms "metformin, salbutamol"
    python 03_transcription/transcribe.py --model sarvam-en
Whisper's result is saved and reused; --redo runs Whisper again.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "01_diarization"))
from diarize import DATA, analysis_audio, env_key, read_recordings, read_rttm  # noqa: E402

WHISPER_MODEL = "medium"
SARVAM_MODEL = "saaras:v4"
SARVAM_MODES = {"sarvam": "codemix", "sarvam-en": "translate"}
SARVAM_OTHER = {"codemix": "translate", "translate": "codemix"}   # also fetched, to show both versions
SARVAM_VERSION = {"codemix": "original", "translate": "english"}
SARVAM_MAX_PIECE_S = 28.0      # the REST API takes at most 30 s of audio per request
SARVAM_MIN_PIECE_S = 0.3       # shorter pieces (a breath, "mm") are not sent
SARVAM_LANGUAGES = {"en": "en-IN", "te": "te-IN"}   # anything else: "unknown" (the API detects it)
SARVAM_MAX_KEYTERMS = 50


def run_whisper(wav, language):
    """Whole recording, with word times. Returns a list of words: text, start, end, probability."""
    import whisper

    model = whisper.load_model(WHISPER_MODEL, device="cpu")
    result = model.transcribe(str(wav), language=language or None, word_timestamps=True,
                              fp16=False, verbose=False)
    return {"model": WHISPER_MODEL, "language": result.get("language"),
            "words": [{"text": w["word"].strip(), "start": round(w["start"], 3), "end": round(w["end"], 3),
                       "probability": round(w["probability"], 3)}
                      for segment in result["segments"] for w in segment.get("words", []) if w["word"].strip()]}


def turn_pieces(audio, rate, start, end):
    """Cut [start, end] into pieces of at most SARVAM_MAX_PIECE_S, each cut at the quietest 50 ms of the last 8 s."""
    import numpy as np

    pieces, hop = [], int(0.05 * rate)
    while end - start > SARVAM_MAX_PIECE_S:
        low = start + SARVAM_MAX_PIECE_S - 8
        window = audio[int(low * rate):int((start + SARVAM_MAX_PIECE_S) * rate)].astype(float)
        energy = [np.sqrt(np.mean(window[i:i + hop] ** 2)) for i in range(0, len(window) - hop, hop)]
        cut = round(low + (int(np.argmin(energy)) * hop + hop / 2) / rate, 3)
        pieces.append((start, cut))
        start = cut
    return pieces + [(start, end)]


def run_sarvam(folder, turns, language, keyterms, mode):
    """Sarvam saaras:v4, one request per turn piece. Returns Whisper-shaped words that already carry their speaker and
    turn (the turn's), with times spread evenly over the piece. Saved as sarvam_stt.json and reused."""
    import io
    import soundfile as sf
    from sarvamai import SarvamAI

    wav = analysis_audio(folder)
    audio, rate = sf.read(str(wav), dtype="int16")
    pieces = [(t["turn"], t["speaker"], a, b) for t in turns for a, b in turn_pieces(audio, rate, t["start"], t["end"])
              if b - a >= SARVAM_MIN_PIECE_S]
    request = {"model": SARVAM_MODEL, "mode": mode, "also": SARVAM_OTHER[mode],
               "language": SARVAM_LANGUAGES.get(language or "", "unknown"),
               "keyterms": list(keyterms)[:SARVAM_MAX_KEYTERMS], "audio": wav.name,
               "pieces": [[turn, round(a, 3), round(b, 3)] for turn, _, a, b in pieces]}
    saved = folder / "sarvam_stt.json"
    if saved.exists():
        result = json.loads(saved.read_text())
        if result.get("request") == request:
            print("Using the saved Sarvam result")
            return result
    key = env_key("SARVAM_API_KEY")
    if not key:
        raise SystemExit("SARVAM_API_KEY is missing: put it in the .env file of this folder")
    client = SarvamAI(api_subscription_key=key)
    print(f"Transcribing {len(pieces)} pieces with Sarvam {SARVAM_MODEL} ({mode}, language {request['language']}) ...",
          flush=True)
    def ask(sound, piece_mode, turn, a, b):
        options = {"model": SARVAM_MODEL, "mode": piece_mode, "language_code": request["language"]}
        if request["keyterms"]:
            options["keyterms"] = request["keyterms"]
        for attempt in range(3):                     # a busy server or a network hiccup: wait and try again
            try:
                return client.speech_to_text.transcribe(file=("piece.wav", sound, "audio/wav"), **options)
            except Exception as error:
                if attempt == 2:
                    raise SystemExit(f"Sarvam speech-to-text failed on turn {turn} ({a:.1f}-{b:.1f} s): {error}")
                time.sleep(3 * (attempt + 1))

    began, words, languages, other = time.time(), [], [], []
    for number, (turn, speaker, a, b) in enumerate(pieces, start=1):
        buffer = io.BytesIO()
        sf.write(buffer, audio[int(a * rate):int(b * rate)], rate, format="WAV", subtype="PCM_16")
        answer = ask(buffer.getvalue(), mode, turn, a, b)
        other.append({"turn": turn, "text": ask(buffer.getvalue(), request["also"], turn, a, b).transcript.strip()})
        texts = answer.transcript.split()
        languages.append(answer.language_code)
        step = (b - a) / max(len(texts), 1)
        words += [{"text": w, "start": round(a + i * step, 3), "end": round(a + (i + 1) * step, 3), "probability": "",
                   "speaker": speaker, "turn": turn} for i, w in enumerate(texts)]
        print(f"  {number}/{len(pieces)}  turn {turn} {speaker}  {a:.1f}-{b:.1f} s  {len(texts)} words", flush=True)
    result = {"model": f"Sarvam {SARVAM_MODEL} ({mode})", "request": request, "runtime_s": round(time.time() - began, 1),
              "language": max(set(languages), key=languages.count) if languages else None, "words": words,
              "other": {"version": SARVAM_VERSION[request["also"]], "pieces": other}}
    saved.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result


def nearest(items, moment):
    """The item (with start/end) that contains the moment, or else the closest one."""
    return min(items, key=lambda x: 0.0 if x["start"] <= moment <= x["end"]
               else min(abs(moment - x["start"]), abs(moment - x["end"])))


def assign_words(words, exclusive, turns):
    """Speaker = who talks at the middle of the word; turn = that speaker's turn at (or nearest to) it."""
    segments = [{"speaker": s, "start": a, "end": b} for s, a, b in exclusive]
    rows = []
    for w in words:
        middle = (w["start"] + w["end"]) / 2
        speaker = nearest(segments, middle)["speaker"]
        turn = nearest([t for t in turns if t["speaker"] == speaker], middle)["turn"]
        rows.append({"word": w["text"], "start": w["start"], "end": w["end"],
                     "probability": w["probability"], "speaker": speaker, "turn": turn})
    return rows


def run_scribe(folder, language, keyterms):
    """ElevenLabs Scribe's words in the same shape as Whisper's (its speaker labels are not used here)."""
    from elevenlabs_api import SCRIBE_MODEL, scribe, spoken_words

    answer = scribe(folder, language, keyterms)
    return {"model": f"ElevenLabs {SCRIBE_MODEL}", "language": answer.get("language_code"),
            "runtime_s": answer.get("runtime_s"), "keyterms": list(keyterms),
            "words": [{k: w[k] for k in ("text", "start", "end", "probability")} for w in spoken_words(answer)]}


def transcribe(rec_id, language=None, redo=False, model="whisper", keyterms=()):
    """model: "whisper" (on this computer), "scribe" (ElevenLabs) or "sarvam" / "sarvam-en" (Sarvam), in the cloud."""
    folder = DATA / rec_id
    raw = folder / "whisper.json"
    with open(folder / "turns.csv") as f:
        turns = [{"turn": int(r["turn"]), "speaker": r["speaker"], "start": float(r["start"]), "end": float(r["end"])}
                 for r in csv.DictReader(f)]
    if model == "scribe":
        result = run_scribe(folder, language, keyterms)
    elif model in SARVAM_MODES:
        result = run_sarvam(folder, turns, language, keyterms, SARVAM_MODES[model])
    elif model != "whisper":
        raise SystemExit(f"Unknown model {model!r}: use whisper, scribe, sarvam or sarvam-en")
    elif redo or not raw.exists():
        print(f"Transcribing {rec_id} with Whisper {WHISPER_MODEL} on CPU (several minutes) ...", flush=True)
        began = time.time()
        result = run_whisper(analysis_audio(folder), language)
        result["runtime_s"] = round(time.time() - began, 1)
        raw.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    else:
        result = json.loads(raw.read_text())
        print(f"Using the saved Whisper result for {rec_id} (--redo to run Whisper again)")

    if model in SARVAM_MODES:                        # each word already belongs to the turn it was cut from
        words = [{"word": w["text"], "start": w["start"], "end": w["end"], "probability": w["probability"],
                  "speaker": w["speaker"], "turn": w["turn"]} for w in result["words"]]
    else:
        words = assign_words(result["words"], read_rttm(folder / "diarization_exclusive.rttm"), turns)

    with open(folder / "words.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["word", "start", "end", "probability", "speaker", "turn"])
        writer.writeheader()
        writer.writerows(words)

    # The chosen version is "text" (used by the next steps); with Sarvam both versions are also kept by name
    primary = SARVAM_VERSION[SARVAM_MODES[model]] if model in SARVAM_MODES else "original"
    lines = []
    for t in turns:
        text = " ".join(w["word"] for w in words if w["turn"] == t["turn"])
        line = {"turn": t["turn"], "speaker": t["speaker"], "start": t["start"], "end": t["end"],
                "words": sum(w["turn"] == t["turn"] for w in words), "text": text}
        if "other" in result:
            other_text = " ".join(p["text"] for p in result["other"]["pieces"] if p["turn"] == t["turn"] and p["text"])
            line.update({f"text_{primary}": text, f"text_{result['other']['version']}": other_text})
        lines.append(line)
    versions = [primary] + ([result["other"]["version"]] if "other" in result else [])
    (folder / "transcript_info.json").write_text(json.dumps(
        {"model": result.get("model", f"Whisper {WHISPER_MODEL}"), "language": result.get("language"),
         "primary": primary, "versions": versions}, indent=2))
    with open(folder / "transcript.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    def readable(t):
        extra = "".join(f"\n({v}) {t[f'text_{v}']}" for v in versions[1:] if t.get(f"text_{v}"))
        return f"[{t['turn']:>2}] {t['speaker']}  {t['start']:6.1f}-{t['end']:6.1f} s\n{t['text']}{extra}"
    (folder / "transcript.txt").write_text("\n\n".join(readable(t) for t in lines if t["text"]) + "\n")

    count = {s: sum(w["speaker"] == s for w in words) for s in sorted({w["speaker"] for w in words})}
    print(f"\n=== {rec_id}: {len(words)} words ({', '.join(f'{s}: {n}' for s, n in count.items())}), "
          f"language {result.get('language')}, {result.get('model', 'Whisper')} took {result.get('runtime_s', '?')} s ===")
    print(f"Empty turns (no words): {[t['turn'] for t in lines if not t['text']]}")
    print(f"Saved in {folder.relative_to(ROOT)}/ (transcript.txt is the readable version)")


def main():
    parser = argparse.ArgumentParser(description="Step 3: transcription (what each speaker said)")
    parser.add_argument("--redo", action="store_true", help="run Whisper again even if a result is saved")
    parser.add_argument("--model", choices=["whisper", "scribe", "sarvam", "sarvam-en"], default="whisper",
                        help="whisper (this computer, default), scribe (ElevenLabs Scribe v2 Medical, cloud), "
                             "sarvam (Sarvam saaras:v4, code-mixed, cloud) or sarvam-en (the same, translated to English)")
    parser.add_argument("--keyterms", default="", help="scribe: comma-separated words to spell correctly")
    args = parser.parse_args()
    keyterms = [t.strip() for t in args.keyterms.split(",") if t.strip()]
    for row in read_recordings():
        transcribe(row["recording_id"], row.get("language"), args.redo, args.model, keyterms)


if __name__ == "__main__":
    main()
