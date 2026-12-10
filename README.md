# Doctor–Patient Role Identification in Recorded Medical Consultations

B.Tech Project (BTP-2) · Ande Karthik and Kalluri Roshan Lal · Guidance: Prof. Parameshwari Krishnamurthy

Speaker diarization can split a recorded consultation into two speakers, **Speaker A** (whoever talks first) and
**Speaker B**, but it cannot tell which of them is the doctor. This project decides the roles and gives a confidence.

1. **Who spoke when.** pyannote finds the two speakers. A voice re-check then fixes short replies that were given
   to the wrong speaker.
2. **Three groups of evidence for each speaker:**
   * **Speech:** 10 timing and voice features measured with Praat.
   * **Medical terms:** medical words found by a biomedical NER model in the transcript.
   * **Video:** faces are linked to the voices, then CLIP checks for a white coat, a stethoscope, and notes or a
     computer.
3. **Decision.** Only the measured values go to an LLM (Sarvam), with the speakers renamed X and Y. It is asked once
   for every combination of the three groups. The answer that uses all three groups is the final decision.

Every step runs on a laptop CPU by default. For four steps an online model can be chosen instead: the ElevenLabs Voice
Isolator, ElevenLabs Scribe for speakers, transcript and medical terms, or Sarvam speech-to-text for Telugu and other
Indian languages. A web app (Flask + React) runs the whole pipeline and shows every stage's output and live log.

![Pipeline](Report%20Latex/figures/pipeline_diagram.png)

## Results

| Recording | Language, length | Result |
|---|---|---|
| MerloLab demonstration video (acted) | English, 6.5 min | Doctor found correctly, confidence **0.95**. All 7 feature combinations chose the doctor. |
| Short Telugu clip | Telugu, 24 s | Doctor found correctly, confidence **0.82** (Sarvam transcript translated to English) |
| Real hospital consultation | Telugu, 3.6 min | Low confidence of **0.62**: the local transcript failed and the video evidence was weak |

The test set is very small, and on MerloLab the simple rule "the first speaker is the doctor" is also right. The
next step is a larger labelled set of consultations. See the report for the full results and limitations.

## Repository layout

```
.
├── speaker identification/      the code: pipeline steps and the website
│   ├── 00_clean_audio/          Step 0  (optional) remove background noise
│   ├── 01_diarization/          Step 1  who spoke when (Speaker A / B)
│   ├── 02_speech_features/      Step 2  10 speech features per speaker
│   ├── 03_transcription/        Step 3  speech to text, each word given to A or B
│   ├── 04_medical_terms/        Step 4  medical terms per speaker, features M1–M4
│   ├── 05_video/                Step 5  face-to-voice link, features V1–V3
│   ├── 06_decision/             Step 6  the LLM decides who is the doctor
│   ├── 07_experiments/          Step 7  the LLM on every feature combination, repeated
│   ├── web/                     website: Flask server + React front end
│   ├── results/llm_sarvam/      Step 7 results on the MerloLab video
│   ├── report/                  older copy of the report source (use Report Latex/)
│   ├── recordings.csv           recordings the command-line scripts process
│   └── requirements.txt
├── Report/                      the final report (PDF)
└── Report Latex/                LaTeX source of the report (main.tex, sections/, figures/)
```

The pipeline is explained step by step in
[speaker identification/README.md](speaker%20identification/README.md). The website is described in
[speaker identification/web/README.md](speaker%20identification/web/README.md).

## Quick start

You need Linux (or WSL), Python 3.12, `ffmpeg`, Node.js (for the website) and a Hugging Face account.

```bash
cd "speaker identification"
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader averaged_perceptron_tagger_eng
sudo apt install ffmpeg
huggingface-cli login          # then accept pyannote/speaker-diarization-community-1 on its model page
```

Create a `.env` file in `speaker identification/` (it is never committed):

```
SARVAM_API_KEY=...         # needed for the role decision and the Sarvam transcript
ELEVENLABS_API_KEY=...     # optional: the ElevenLabs models
```

Run the website:

```bash
cd web/frontend && npm install && npm run build && cd ../..
python web/server/app.py       # open http://127.0.0.1:5000 and upload a video or audio file
```

You can also run each step from the command line. See
[speaker identification/README.md](speaker%20identification/README.md).

## Not in this repository

* **Videos and audio.** The English test videos belong to other people, and one Telugu recording is a real
  consultation recorded in a hospital.
* **`data/` and `uploads/`.** The pipeline writes its outputs there: audio, transcripts and face snapshots. Running
  the pipeline makes them again.
* **`.env`** (API keys), **`.venv`** and **`node_modules`**.

## Report

* PDF: [Report/BTP2_Doctor_Patient_Role_Identification_Report.pdf](Report/BTP2_Doctor_Patient_Role_Identification_Report.pdf)
* LaTeX source: [Report Latex/](Report%20Latex/)
