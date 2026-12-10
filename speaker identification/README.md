# Speaker identification: who is the doctor, who is the patient

This folder holds the code of the BTP-2 pipeline. A recorded consultation (video or audio) is split into two
speakers: **Speaker A** is whoever talks first and **Speaker B** is the other person. Features are measured for each
speaker, and an LLM (Sarvam) reads only those features and decides which speaker is the doctor, with a confidence.

The pipeline was tested on three recordings: the MerloLab demonstration video (English), a 24-second Telugu clip, and
a real 3.6-minute Telugu consultation recorded in a hospital. See the report in `../Report/` for the results.

| Step | Folder | What it does |
|---|---|---|
| 0 | `00_clean_audio/` | optional, off by default: remove background noise (ElevenLabs Voice Isolator) |
| 1 | `01_diarization/` | who spoke when: Speaker A and B, overlapping speech kept, voice re-check |
| 2 | `02_speech_features/` | 10 speech features per speaker: timing, pitch, speed, pauses |
| 3 | `03_transcription/` | speech to text, with every word given to A or B |
| 4 | `04_medical_terms/` | medical terms per speaker and 4 features (M1–M4) |
| 5 | `05_video/` | faces linked to A and B; white coat or scrubs, stethoscope, notes or computer (V1–V3) |
| 6 | `06_decision/` | the LLM reads the features and says who is the doctor |
| 7 | `07_experiments/` | the LLM on every combination of feature groups, asked several times |
| | `web/` | website: upload a recording, run every step, see every output |

Each step folder also has a short `.md` file: the feature definitions (`feature_list.md`) or the method
(`06_decision/approach.md`).

## Setup

Run every command in this README from this folder (`speaker identification/`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader averaged_perceptron_tagger_eng   # Step 4's noun check
sudo apt install ffmpeg                                    # takes the audio out of a video
huggingface-cli login                                      # Step 1 (pyannote)
```

* **pyannote:** it needs a Hugging Face token, and you must accept the conditions of
  `pyannote/speaker-diarization-community-1` on its model page.
* **Offline models:** Steps 4 and 5 run offline (`HF_HUB_OFFLINE=1`). To download their models
  (`d4data/biomedical-ner-all` and CLIP `openai/clip-vit-base-patch32`), run each step once with
  `HF_HUB_OFFLINE=0`. Whisper downloads its model by itself on the first run.
* **API keys:** put them in a `.env` file in this folder. It is never committed.
  ```
  SARVAM_API_KEY=...        # Steps 6–7, and the Sarvam transcript
  ELEVENLABS_API_KEY=...    # optional: the ElevenLabs models
  ```
* **Recordings:** they are not in git. `recordings.csv` lists the recordings the command-line scripts process:
  each file's path (relative to this folder), the part to analyse (start and end, in seconds), the language and
  which speaker is the doctor. It expects the videos in `../Videos/`.
* **Outputs:** they go to `data/<recording_id>/` and `results/`. `data/` is not in git; running the steps makes it
  again.

## Website

```bash
cd web/frontend && npm install && npm run build && cd ../..   # once, and after changing the website (needs Node.js)
python web/server/app.py                                      # then open http://127.0.0.1:5000
```

Upload a video or audio file. You can also set a start and end, the language, and the model for each step. The
steps run in order, one recording at a time, and each step's output and log appear as it finishes. On a recording's
page you can:

* stop an analysis;
* read the transcript in English or in the original language (Sarvam only);
* use "Run again with other models": this makes a new recording from the same file and reuses saved results that
  still apply.

Uploaded files go to `uploads/` and outputs to `data/<id>/`. The website has its own README: `web/README.md`.

## Model choices

Everything runs on this computer by default. The online choices send the audio to ElevenLabs or Sarvam.

| Step | Default (this computer) | Online choice | Command line |
|---|---|---|---|
| 0, clean audio | off | ElevenLabs Voice Isolator | `python 00_clean_audio/clean_audio.py file.mp4` |
| 1, who spoke when | pyannote community-1 + voice re-check | ElevenLabs Scribe (one speaker per word, at most 2 speakers) | `diarize.py file.mp4 --model scribe` |
| 3, transcript | Whisper medium | ElevenLabs Scribe v2 Medical, optional key terms | `transcribe.py --model scribe --keyterms "a, b"` |
| 3, transcript | Whisper medium | Sarvam saaras:v4: code-mixed (`sarvam`) or translated to English (`sarvam-en`); for Telugu and other Indian languages | `transcribe.py --model sarvam-en` |
| 4, medical terms | d4data biomedical NER | ElevenLabs entity detection: drugs, conditions, injuries, tests and treatments, measurements (no symptoms, body parts or history) | `medical_terms.py --model scribe` |

* **ElevenLabs:** these need `ELEVENLABS_API_KEY`. All Scribe choices share one request per recording (model
  `scribe_v2_medical`), saved as `elevenlabs_scribe.json` (code in `01_diarization/elevenlabs_api.py`).
* **Scribe and overlap:** Scribe never marks two people talking at once, so the interruption feature is 0 with
  it. With a third voice (such as MerloLab's narrator) Scribe may split "narrator vs everyone else"; cut such
  parts out with start and end.
* **Sarvam:** it needs `SARVAM_API_KEY` and gets one request per turn (at most 28 s each). Both versions (English
  and the original language) are saved. The version you chose is the one Step 4 uses.
* **Speaker labels:** whichever model finds the speakers, Speaker A is whoever talks first. Words and medical terms
  always go to the speakers found in Step 1.

## Step 1: who spoke when

```bash
python 01_diarization/diarize.py --all     # every recording in recordings.csv
python 01_diarization/diarize.py "file.mp4" --start 11.2 --end 315 --id my_name
```

* **pyannote:** community-1, 2 speakers, on CPU. It takes about 1.5 minutes per minute of audio. Its result is saved
  and reused; `--redo` runs it again.
* **Audio:** ffmpeg takes the audio from the file (16 kHz mono). MerloLab uses 11.2–315 s, which cuts out the
  narrator at the start and the end.
* **Turns:** a turn is one speaker's speech until the other person speaks. Silences inside it count as pauses.
  Pieces shorter than 0.2 s are dropped, and the other person must talk for at least 0.2 s to end a turn.
* **Voice re-check:** after pyannote, every segment is cut at its pauses. Each piece of at least 1 s gets a voice
  fingerprint (pyannote's embedding model). It moves to the other speaker if it sounds closer to that speaker's
  average voice. This runs for two rounds.

Output in `data/<recording_id>/`:

| File | Contents |
|---|---|
| `audio_16k.wav` | the analysed audio; every time in the other files is measured from its start |
| `pyannote.rttm`, `pyannote_exclusive.rttm` | pyannote's own result, with and without overlapping speech |
| `voice_recheck.csv` | every piece the voice re-check looked at, and where it went |
| `elevenlabs_scribe.json` | Scribe's answer (only with an ElevenLabs choice) |
| `diarization.rttm` | the final segments (Speaker_A / Speaker_B), used by every later step |
| `diarization_exclusive.rttm` | the same, with only one speaker at any moment (for the transcript and the video link) |
| `turns.csv` | turn, speaker, start, end, duration, overlap_s (seconds the other person also talks) |
| `info.json` | source file, cut, model, run time, turns and talk time per speaker |

## Step 2: speech features

```bash
python 02_speech_features/speech_features.py
```

This step reads `turns.csv` and the original audio, using Praat through parselmouth. It measures 10 features for
A and B:

* **Timing:** talk share, median turn length, turn length variation, interruptions per minute, initiative share,
  response gap.
* **Voice:** pitch variation, rising turn ends, articulation rate, pause rate.

Output: `turn_features.csv` and `speaker_features.csv`. Definitions: `02_speech_features/feature_list.md`.

## Step 3: transcript

```bash
python 03_transcription/transcribe.py      # --redo runs Whisper again; --model scribe / sarvam / sarvam-en
```

* **Whisper medium:** it runs once on the whole recording on CPU, with the time of every word. It takes 2–3 minutes
  per minute of audio and needs about 4.5 GB of memory, so close other large programs first.
* **Word to speaker:** each word goes to the speaker talking at its middle, then to that speaker's turn.

Output: `whisper.json` (reused next time), `transcript_info.json`, `words.csv`, `transcript.csv` and
`transcript.txt`.

## Step 4: medical terms

```bash
python 04_medical_terms/medical_terms.py   # --model scribe for ElevenLabs entity detection
```

`d4data/biomedical-ner-all` runs on every sentence of the transcript. A term is kept only if it contains a noun
(NLTK tagger). The model reads English only; for Telugu, use the Sarvam transcript translated to English.

* **Doctor side:** medication, dosage, test and treatment terms.
* **Patient side:** symptom, body part, history and condition terms.

| Feature | Meaning |
|---|---|
| M1 | doctor-side terms per 100 words |
| M2 | patient-side terms said in statements, per 100 words |
| M3 | patient-side terms said in questions, per 100 words |
| M4 | share of the different doctor-side terms this speaker mentioned first |

Output: `medical_terms.csv` and `medical_features.csv`.

## Step 5: video

```bash
python 05_video/video_features.py
```

1. **Faces:** YuNet finds faces 10 times per second.
2. **People:** SFace fingerprints and k-means group the faces into 2 people.
3. **Link:** each person is linked to Speaker A or B, from who is on screen while each one talks and from mouth
   movement.
4. **Looks:** CLIP gives each person the probability of a white coat or scrubs (V1), a stethoscope (V2), and notes
   or a computer (V3). V4 says how sure the face-to-voice link is.

YuNet and SFace are in `05_video/models/`; CLIP comes from the Hugging Face cache. Output: `video_faces.csv`,
`video_people.jpg` (to check the grouping by eye), `video_info.json` and `video_features.csv`.

## Step 6: LLM decision

Each feature group (S = speech, M = medical terms, V = video) becomes a card of measured values and their plain
meaning. The LLM never sees which direction we expect a feature to point. The speakers are called X and Y, and which
real speaker is X is picked at random (fixed per recording and combination). This stops a habit of choosing the
first-listed speaker from always favouring Speaker A.

The website runs this step. Sarvam (`sarvam-105b-conversations`, temperature 0) is asked once for every combination of
the available groups: each alone, each pair, and all three, so up to 7 calls. The answer with all groups is the final
decision, and the LLM's stated confidence is the score. Output in `data/<id>/`: `decision.json` (results) and
`decision_calls.jsonl` (every question and answer). Only the feature cards are sent to Sarvam, never the recording.

## Step 7: experiments

```bash
python 07_experiments/llm_combinations.py     # needs SARVAM_API_KEY; --redo asks every question again
```

This runs for every recording in `recordings.csv`.

* **Questions:** the 7 combinations of S, M and V, plus one where the LLM reads the whole transcript instead of
  features.
* **Repeats:** each is asked in both speaker orders, 3 times each, at temperature 0.7, so 6 answers per
  combination.
* **Result:** the confidence is the average probability over the 6 answers. Agreement, and whether both orders
  give the same answer, are reported too.
* **Baseline:** "the first speaker is the doctor".

Output in `results/llm_sarvam/`: `summary.csv`, `summary.md` and `calls_<recording>.jsonl`, which holds every
question and answer. Answers are reused when the question is unchanged.
