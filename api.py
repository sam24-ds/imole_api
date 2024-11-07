from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import torch
import numpy as np
import scipy.io.wavfile
import google.generativeai as genai
from transformers import VitsModel, AutoTokenizer
from pydub import AudioSegment
import uvicorn
import os
from typing import Optional
from starlette.middleware.sessions import SessionMiddleware

app = FastAPI(
    title="Voice Chatbot API",
    description="API for voice chat in Fon and Yoruba languages",
    version="1.0.0"
)

# Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration de l'API Gemini
GOOGLE_API_KEY = ''
genai.configure(api_key=GOOGLE_API_KEY)
transcription_model = genai.GenerativeModel(model_name="gemini-1.5-pro-002")
chat_model = genai.GenerativeModel('gemini-1.5-flash-002')

class TTSModels:
    def __init__(self):
        self.fon_model = VitsModel.from_pretrained("facebook/mms-tts-fon")
        self.fon_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-fon")
        self.yor_model = VitsModel.from_pretrained("facebook/mms-tts-yor")
        self.yor_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-yor")

tts_models = TTSModels()

def get_language_context(language: str, use_english_bridge: bool = True) -> dict:
    """Retourne le contexte et les instructions spécifiques à chaque langue."""
    contexts = {
        "fon": {
            "name": "Fongbe",
            "transcription_prompt": """
            Please accurately transcribe this audio in Fon language.
            Provide only the raw transcription text.
            If the audio is unclear, indicate this.
            """,
            "direct_chat_prompt": """
            You are a helpful assistant who speaks Fon fluently.
            Consider Fon cultural context and expressions in your response.
            Respond directly in Fon to the following Fon message: {text}
            Make sure to maintain the conversation entirely in Fon.
            """,
            "translation_prompt": """
            Translate the following Fon text to English.
            Keep the translation natural and contextually accurate.
            Text: {text}
            """,
            "chat_prompt": """
            You are a helpful assistant who speaks Fon fluently.
            Consider Fon cultural context and expressions in your response.
            The user's message in English is: {text}
            Please provide a natural response in English that will later be translated to Fon.
            """,
            "final_translation_prompt": """
            Translate the following English response to Fon.
            Ensure the translation sounds natural and uses appropriate Fon expressions:
            English: {text}
            """
        },
        "yor": {
            "name": "Yoruba",
            "transcription_prompt": """
            Please accurately transcribe this audio in Yoruba language.
            Provide only the raw transcription text.
            If the audio is unclear, indicate this.
            """,
            "direct_chat_prompt": """
            You are a helpful assistant who speaks Yoruba fluently.
            Consider Yoruba cultural context and expressions in your response.
            Respond directly in Yoruba to the following Yoruba message: {text}
            Make sure to maintain the conversation entirely in Yoruba.
            """,
            "translation_prompt": """
            Translate the following Yoruba text to English.
            Keep the translation natural and contextually accurate.
            Text: {text}
            """,
            "chat_prompt": """
            You are a helpful assistant who speaks Yoruba fluently.
            Consider Yoruba cultural context and expressions in your response.
            The user's message in English is: {text}
            Please provide a natural response in English that will later be translated to Yoruba.
            """,
            "final_translation_prompt": """
            Translate the following English response to Yoruba.
            Ensure the translation sounds natural and uses appropriate Yoruba expressions:
            English: {text}
            """
        }
    }
    return contexts.get(language, {})

def convert_audio(audio_file: UploadFile) -> str:
    """Convertit l'audio uploadé en format compatible."""
    try:
        temp_path = f"temp_input_{audio_file.filename}"
        compatible_path = f"compatible_{audio_file.filename}"
        
        with open(temp_path, "wb") as buffer:
            content = audio_file.file.read()
            buffer.write(content)
        
        audio = AudioSegment.from_file(temp_path)
        audio = audio.set_channels(1)
        audio = audio.set_frame_rate(16000)
        audio.export(compatible_path, format='wav')
        
        os.remove(temp_path)
        return compatible_path
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de conversion audio: {str(e)}")

def transcribe_audio(audio_path: str, language: str) -> str:
    """Transcrit l'audio avec le contexte linguistique approprié."""
    try:
        context = get_language_context(language)
        audio_file = genai.upload_file(path=audio_path)
        response = transcription_model.generate_content([
            context["transcription_prompt"],
            audio_file
        ])
        return response.text.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de transcription: {str(e)}")

def generate_direct_response(text: str, language: str, history: list) -> str:
    """Génère une réponse directement dans la langue cible."""
    try:
        context = get_language_context(language)
        prompt = context["direct_chat_prompt"].format(text=text)
        response = chat_model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de génération de réponse directe: {str(e)}")
    
def process_with_english_bridge(text: str, language: str, history: list) -> str:
    """Traite la réponse en passant par l'anglais."""
    try:
        context = get_language_context(language)
        
        # Traduction vers l'anglais
        english_prompt = context["translation_prompt"].format(text=text)
        english_translation = chat_model.generate_content(english_prompt).text.strip()
        
        # Génération de réponse en anglais
        response_prompt = context["chat_prompt"].format(text=english_translation)
        english_response = chat_model.generate_content(response_prompt).text.strip()
        
        # Traduction vers la langue cible
        final_prompt = context["final_translation_prompt"].format(text=english_response)
        final_response = chat_model.generate_content(final_prompt).text.strip()
        
        return final_response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de traitement via l'anglais: {str(e)}")

def text_to_speech(text: str, language: str) -> str:
    """Convertit le texte en parole."""
    try:
        if language == "fon":
            model = tts_models.fon_model
            tokenizer = tts_models.fon_tokenizer
        elif language == "yor":
            model = tts_models.yor_model
            tokenizer = tts_models.yor_tokenizer
        else:
            raise HTTPException(status_code=400, detail="Langue non supportée")

        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            output = model(**inputs).waveform
        
        output = output.cpu()
        data_np = output.numpy()
        data_np_squeezed = np.squeeze(data_np)
        data_np_normalized = np.int16(data_np_squeezed * 32767)
        
        output_file = f"output_{language}.wav"
        scipy.io.wavfile.write(output_file, 
                             rate=model.config.sampling_rate, 
                             data=data_np_normalized)
        return output_file
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur de synthèse vocale: {str(e)}")


@app.post("/chat/{language}")
async def chat(
    request: Request,
    language: str, 
    audio_file: UploadFile = File(...),
    use_english_bridge: bool = Query(
        default=False,
        description="Utiliser l'anglais comme langue intermédiaire pour améliorer la qualité de la réponse"
    )
):
    """
    Endpoint principal pour le chat vocal.
    
    - language: 'fon' ou 'yor'
    - audio_file: fichier audio au format WAV
    - use_english_bridge: si True, utilise l'anglais comme langue intermédiaire
    """
    if language not in ["fon", "yor"]:
        raise HTTPException(status_code=400, detail="Langue non supportée. Utilisez 'fon' ou 'yor'")
    
    try:
        # Récupération de l'historique de la conversation
        try:
            session = await request.session()
        except TypeError:
            # Si la session n'est pas disponible, créez-en une nouvelle
            session = {}
        history = session.get(f"{language}_history", [])
        
        # Conversion de l'audio
        compatible_audio = convert_audio(audio_file)
        
        # Transcription
        transcription = transcribe_audio(compatible_audio, language)
        
        # Mise à jour de l'historique
        history.append(transcription)
        session[f"{language}_history"] = history
        
        # Génération de la réponse
        if use_english_bridge:
            final_response = process_with_english_bridge(transcription, language, history)
        else:
            final_response = generate_direct_response(transcription, language, history)
        
        # Mise à jour de l'historique
        history.append(final_response)
        session[f"{language}_history"] = history
        
        # Génération de l'audio de réponse
        output_audio = text_to_speech(final_response, language)
        
        # Nettoyage des fichiers temporaires
        os.remove(compatible_audio)
        
        return FileResponse(
            output_audio,
            media_type="audio/wav",
            filename=f"response_{language}.wav",
            background=None
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Nettoyage des fichiers temporaires
        try:
            for file in [compatible_audio, f"output_{language}.wav"]:
                if os.path.exists(file):
                    try:
                        os.remove(file)
                    except:
                        pass
        except UnboundLocalError:
            # Si compatible_audio n'a pas été défini, ne rien faire
            pass
# Ajout du middleware de session
app.add_middleware(SessionMiddleware, secret_key="your_secret_key")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)