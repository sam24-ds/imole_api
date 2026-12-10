# imole_api — Voice Chatbot for Fon and Yoruba

> A voice assistant for two West African languages, **Fongbe (Fon)** and **Yoruba**. You speak to it, it transcribes your message, generates an answer with Google **Gemini**, and replies **out loud** in the same language using Meta's **MMS** text-to-speech models.

The project is available in two forms:

- a **REST API** built with **FastAPI** (`api.py`), for integration into other applications;
- two **web demos** built with **Gradio** (`imo_simple.py` and `imo_en_trs.py`), for testing in the browser with a microphone.

---

## 1. How it works

```
 🎤 voice message (Fon / Yoruba)
        │
        ▼
 ┌─────────────────────┐
 │ Audio normalization │  pydub → mono, 16 kHz WAV
 └─────────┬───────────┘
           ▼
 ┌─────────────────────┐
 │   Transcription     │  Gemini 1.5 Pro (audio → text)
 └─────────┬───────────┘
           ▼
 ┌─────────────────────────────────────────────────────────┐
 │ Response generation — Gemini 1.5 Flash                  │
 │                                                         │
 │  Direct mode:     answer directly in Fon / Yoruba       │
 │  English bridge:  translate → EN, answer in EN,         │
 │                   translate the answer back → Fon / Yor │
 └─────────┬───────────────────────────────────────────────┘
           ▼
 ┌─────────────────────┐
 │   Text-to-speech    │  facebook/mms-tts-fon · facebook/mms-tts-yor (VITS)
 └─────────┬───────────┘
           ▼
 🔊 spoken answer (WAV)
```

**Two response strategies** are implemented:

- **Direct mode** — Gemini is prompted to answer directly in the target language, taking cultural context into account.
- **English bridge** — because LLMs are much stronger in English than in low-resource languages, the message is translated to English, answered in English, then translated back. This costs three LLM calls instead of one, but can improve the quality of the reasoning.

---

## 2. Project structure

```
imole_api/
├── api.py             # FastAPI REST API: POST /chat/{language}
├── imo_simple.py      # Gradio demo — direct mode
├── imo_en_trs.py      # Gradio demo — English bridge mode
├── output_fon.wav     # Sample spoken answer in Fon (8 s)
├── output_yor.wav     # Sample spoken answer in Yoruba (26 s)
├── requirements.txt   # Pinned dependencies
└── .gitignore
```

### The three entry points compared

| | `api.py` | `imo_simple.py` | `imo_en_trs.py` |
|---|---|---|---|
| Interface | REST API (FastAPI) | Web UI (Gradio) | Web UI (Gradio) |
| Input | Uploaded audio file | Microphone or file | Microphone or file |
| Languages | Fon, Yoruba | Fon, Yoruba, French, English | Fon, Yoruba, French, English |
| Response strategy | Direct **or** English bridge (query parameter) | Direct | English bridge (Fon/Yoruba), direct (FR/EN) |
| Output | WAV file | Audio + transcription and answer as text | Audio + transcription and answer as text |
| Spoken answer | Fon, Yoruba | Fon, Yoruba only | Fon, Yoruba only |

French and English are accepted in the Gradio demos for transcription and text answers; no voice is generated for them since there is no TTS model loaded for these languages.

---

## 3. Prerequisites

- **Python 3.10+**
- **FFmpeg** installed on the system and available in the `PATH` — required by `pydub` to read and convert audio files (<https://ffmpeg.org>).
- A **Google AI (Gemini) API key** — <https://aistudio.google.com>
- ~1 GB of disk space for the two MMS-TTS models, downloaded automatically from Hugging Face on first launch.
- A GPU is **not** required: the TTS models run on CPU.

---

## 4. Installation

```bash
git clone https://github.com/sam24-ds/imole_api.git
cd imole_api

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### API key

The key is currently **hard-coded as an empty string** at the top of each script:

```python
GOOGLE_API_KEY = ''
```

Fill it in each of the three files — or, better, read it from an environment variable (`python-dotenv` is already in the requirements):

```python
from dotenv import load_dotenv
load_dotenv()
GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]
```

with a `.env` file at the project root (already ignored by `.gitignore`):

```dotenv
GOOGLE_API_KEY=your_gemini_key_here
```

---

## 5. Usage

### 5.1 REST API

```bash
python api.py
```

The server starts on `http://0.0.0.0:8000`. The interactive Swagger documentation is available at <http://localhost:8000/docs>.

#### `POST /chat/{language}`

| Parameter | In | Type | Description |
|-----------|----|------|-------------|
| `language` | path | `fon` \| `yor` | Conversation language |
| `audio_file` | form-data | file | Voice message (any format FFmpeg can read) |
| `use_english_bridge` | query | bool, default `false` | Use English as an intermediate language |

**Response:** `audio/wav` file (`response_{language}.wav`) containing the spoken answer.

**Errors:** `400` unsupported language or unreadable audio · `500` transcription, generation or TTS failure.

**Example:**

```bash
curl -X POST "http://localhost:8000/chat/yor?use_english_bridge=true" \
     -F "audio_file=@my_question.wav" \
     -o response_yor.wav
```

> ⚠️ In the current version this endpoint fails on every request — see [§6 Known issues](#6-known-issues).

### 5.2 Gradio demos

```bash
python imo_simple.py      # direct mode
python imo_en_trs.py      # English bridge mode
```

Open the local URL shown in the terminal, choose a language, record or upload a message, and click **"Traiter l'audio"**. The UI is in French.

> Both demos launch with `share=True`, which also creates a **public** `*.gradio.live` link valid for 72 hours. Anyone with the link can use the app — and your Gemini quota. Set `share=False` for local-only use.

---

## 6. Known issues

### Blocking

- **The API never returns the audio.** In `api.py`, the `finally` block deletes `output_{language}.wav` *before* FastAPI streams the `FileResponse`, which then fails with `RuntimeError: File at path output_yor.wav does not exist`. Fix: delete the file after sending it with a background task:
  ```python
  from starlette.background import BackgroundTask
  return FileResponse(output_audio, media_type="audio/wav",
                      filename=f"response_{language}.wav",
                      background=BackgroundTask(os.remove, output_audio))
  ```
  and remove `output_{language}.wav` from the `finally` cleanup list.
- **Retired Gemini models.** `gemini-1.5-pro-002` and `gemini-1.5-flash-002` were retired by Google in September 2025. Replace them with current Gemini models in all three scripts. The `google-generativeai` SDK used here has also been superseded by Google's newer `google-genai` SDK.

### Functional

- **Conversation history is never kept.** `request.session` is a dictionary, not a function: `await request.session()` always raises `TypeError`, which is caught, so the session is reset to `{}` on every request. In addition, `history` is passed to the generation functions but never used in the prompts. Use `session = request.session` and include the history in the prompt to give the bot a memory.
- **Error detection by keyword.** The Gradio demos treat any transcription containing the word *"erreur"* as an error, so a user who actually says that word gets an error message instead of an answer.
- **HTTP errors are re-wrapped.** The outer `try/except` in `/chat` turns every `HTTPException` (including `400`s) into a `500`.

### Security

- **Hard-coded secrets.** The session `secret_key` is `"your_secret_key"` and the Gemini key is set in the source code. Load both from environment variables.
- **Uploaded filename used as a path.** Temporary files are named after the client-supplied `audio_file.filename`, which can contain `../`. Use a random name (`uuid4`) or `tempfile` instead.
- **Shared output filenames.** All requests in the same language write to the same `output_{language}.wav`, so concurrent requests can overwrite each other's answers.
- **Permissive CORS.** `allow_origins=["*"]` together with `allow_credentials=True` should be restricted to known origins before deployment.

### Housekeeping

- `requirements.txt` is a full `pip freeze` and includes unused packages (Streamlit, Vertex AI, BigQuery…). A short list of direct dependencies would be easier to maintain: `fastapi`, `uvicorn`, `python-multipart`, `itsdangerous`, `gradio`, `google-generativeai`, `transformers`, `torch`, `scipy`, `numpy`, `pydub`, `python-dotenv`.
- `output_fon.wav` and `output_yor.wav` are overwritten by every run; move them to an `examples/` folder if they are meant as samples.

---

## 7. Models and licenses

| Component | Model | Provider |
|-----------|-------|----------|
| Transcription | `gemini-1.5-pro-002` *(retired)* | Google |
| Conversation / translation | `gemini-1.5-flash-002` *(retired)* | Google |
| Fon TTS | [`facebook/mms-tts-fon`](https://huggingface.co/facebook/mms-tts-fon) | Meta — Massively Multilingual Speech |
| Yoruba TTS | [`facebook/mms-tts-yor`](https://huggingface.co/facebook/mms-tts-yor) | Meta — Massively Multilingual Speech |

> The MMS-TTS models are released under the **CC-BY-NC 4.0** license, which does not allow commercial use. Check the model cards before any commercial deployment.

This repository does not include a license file yet.
