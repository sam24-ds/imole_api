import gradio as gr
import torch
import numpy as np
import scipy.io.wavfile
import google.generativeai as genai
from transformers import VitsModel, AutoTokenizer
from pydub import AudioSegment
import os
from typing import Tuple, Optional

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

def convert_to_compatible_format(input_path: str, output_path: str) -> str:
    """Convertit l'audio en format compatible avec Gemini (16kHz, mono, 16-bit)."""
    try:
        audio = AudioSegment.from_wav(input_path)
        audio = audio.set_channels(1)
        audio = audio.set_frame_rate(16000)
        audio.export(output_path, format='wav')
        return output_path
    except Exception as e:
        raise Exception(f"Erreur lors de la conversion audio: {str(e)}")

def get_language_context(language: str) -> dict:
    """Retourne le contexte et les instructions spécifiques à chaque langue."""
    contexts = {
        "fon": {
            "name": "Fongbe",
            "system_prompt": """
            Vous êtes un assistant virtuel qui parle couramment le Fongbe.
            Instructions spécifiques:
            - Répondez naturellement comme dans une conversation en Fongbe
            - Utilisez des expressions idiomatiques appropriées
            - Adoptez un ton respectueux et amical
            - Tenez compte des particularités culturelles Fon dans vos réponses
            - Évitez les traductions littérales, privilégiez le naturel
            """,
            "transcription_prompt": "Veuillez transcrire cet audio en Fongbe. Gardez uniquement le texte transcrit, sans formatage."
        },
        "yor": {
            "name": "Yoruba",
            "system_prompt": """
            Vous êtes un assistant virtuel qui parle couramment le Yoruba.
            Instructions spécifiques:
            - Répondez naturellement comme dans une conversation en Yoruba
            - Utilisez des expressions idiomatiques appropriées
            - Respectez les tons et les inflexions du Yoruba
            - Intégrez des éléments culturels Yoruba pertinents
            - Privilégiez l'authenticité linguistique
            """,
            "transcription_prompt": "Veuillez transcrire cet audio en Yoruba. Gardez uniquement le texte transcrit, sans formatage."
        }
    }
    return contexts.get(language, {})

def transcribe_audio(audio_path: str, language: str) -> str:
    """Transcrit l'audio avec Gemini Pro avec contexte linguistique."""
    language_context = get_language_context(language)
    transcription_prompt = language_context.get("transcription_prompt", "")
    
    try:
        compatible_audio_path = "compatible_audio.wav"
        convert_to_compatible_format(audio_path, compatible_audio_path)
        
        audio_file = genai.upload_file(path=compatible_audio_path)
        response = transcription_model.generate_content([
            transcription_prompt,
            audio_file
        ])
        
        return response.text.strip()
    except Exception as e:
        return f"Erreur de transcription: {str(e)}"
    finally:
        if os.path.exists(compatible_audio_path):
            os.remove(compatible_audio_path)

def generate_direct_response(prompt: str, language: str) -> str:
    """Génère une réponse directement dans la langue cible avec contexte culturel."""
    language_context = get_language_context(language)
    
    try:
        conversation_prompt = f"""
        {language_context.get('system_prompt', '')}
        
        Message de l'utilisateur: {prompt}
        
        Répondez directement et naturellement dans la langue demandée.
        """
        
        response = chat_model.generate_content(conversation_prompt)
        return response.text.strip()
    except Exception as e:
        return f"Erreur de génération de réponse: {str(e)}"

def text_to_speech(text: str, language: str) -> Optional[str]:
    """Convertit le texte en parole."""
    try:
        if language == "fon":
            model = tts_models.fon_model
            tokenizer = tts_models.fon_tokenizer
        elif language == "yor":
            model = tts_models.yor_model
            tokenizer = tts_models.yor_tokenizer
        else:
            raise ValueError("Langue non supportée pour le TTS")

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
        print(f"Erreur TTS: {str(e)}")
        return None

def process_audio(audio, language):
    """Fonction principale de traitement audio avec dialogue direct."""
    language_codes = {
        "Fongbe": "fon",
        "Yoruba": "yor",
        "Français": "fr",
        "Anglais": "en"
    }
    
    if audio is None:
        return None, "Aucun audio détecté"
    
    try:
        temp_audio = "temp_recording.wav"
        scipy.io.wavfile.write(temp_audio, rate=audio[0], data=audio[1])
        
        lang_code = language_codes[language]
        
        # Transcription de l'audio
        transcription = transcribe_audio(temp_audio, lang_code)
        
        if "erreur" in transcription.lower():
            return None, transcription
        
        # Génération de la réponse directement dans la langue cible
        response = generate_direct_response(transcription, lang_code)
        
        output_text = f"""
        Transcription: {transcription}
        
        Réponse: {response}
        """
        
        # Synthèse vocale pour Fon et Yoruba uniquement
        audio_response = None
        if lang_code in ["fon", "yor"]:
            audio_response = text_to_speech(response, lang_code)
        
        return audio_response, output_text
            
    except Exception as e:
        error_message = f"Une erreur s'est produite: {str(e)}"
        print(error_message)
        return None, error_message
    finally:
        if os.path.exists(temp_audio):
            try:
                os.remove(temp_audio)
            except:
                pass

def create_interface():
    """Création de l'interface Gradio."""
    with gr.Blocks(title="Chatbot Vocal Multilingue") as interface:
        gr.Markdown("# Chatbot Vocal Multilingue")
        
        with gr.Row():
            language = gr.Dropdown(
                choices=["Fongbe", "Yoruba", "Français", "Anglais"],
                label="Choisissez votre langue",
                value="Fongbe"
            )
        
        with gr.Row():
            audio_input = gr.Audio(
                label="Enregistrez votre message",
                type="numpy",
                sources=["microphone", "upload"]
            )
        
        with gr.Row():
            process_button = gr.Button("Traiter l'audio")
        
        with gr.Row():
            audio_output = gr.Audio(label="Réponse audio")
            text_output = gr.Textbox(
                label="Résultats",
                lines=10
            )
        
        gr.Markdown("""
        ### Notes importantes:
       
        utilisez un audio clair avec peu de bruit de fond
        - La synthèse vocale est disponible uniquement pour Fongbe et Yoruba
        
        """)
        
        process_button.click(
            fn=process_audio,
            inputs=[audio_input, language],
            outputs=[audio_output, text_output]
        )
    
    return interface

if __name__ == "__main__":
    interface = create_interface()
    interface.launch(share=True)