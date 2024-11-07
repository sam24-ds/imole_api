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
        # Conversion en mono
        audio = audio.set_channels(1)
        # Sous-échantillonnage à 16kHz
        audio = audio.set_frame_rate(16000)
        # Export en 16-bit WAV
        audio.export(output_path, format='wav')
        return output_path
    except Exception as e:
        raise Exception(f"Erreur lors de la conversion audio: {str(e)}")

def transcribe_audio(audio_path: str, language: str) -> str:
    """Transcrit l'audio avec Gemini Pro après conversion au format approprié."""
    transcription_prompt = f"""
    Please transcribe this audio in {language} language.
    Provide only the raw transcription text without any timestamps or formatting.
    If the audio is silent or unintelligible, please indicate this clearly.
    """
    
    try:
        # Conversion en format compatible
        compatible_audio_path = "compatible_audio.wav"
        convert_to_compatible_format(audio_path, compatible_audio_path)
        
        # Upload et transcription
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

def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    """Traduit le texte en utilisant Gemini Pro."""
    try:
        translation_prompt = f"""
        Translate the following text:
        From: {source_lang}
        To: {target_lang}
        Text: {text}
        
        Please provide only the translated text without any explanations.
        """
        response = chat_model.generate_content(translation_prompt)
        return response.text.strip()
    except Exception as e:
        return f"Erreur de traduction: {str(e)}"

def generate_response(prompt: str, language: str) -> str:
    """Génère une réponse avec Gemini Pro."""
    try:
        conversation_prompt = f"""
        You are a helpful assistant speaking in {language}.
        Please provide a natural and conversational response to the following:
        
        {prompt}
        """
        response = chat_model.generate_content(conversation_prompt)
        return response.text.strip()
    except Exception as e:
        return f"Erreur de génération de réponse: {str(e)}"

def text_to_speech(text: str, language: str) -> Optional[str]:
    """Convertit le texte en parole avec gestion d'erreurs améliorée."""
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
        
        # Normalisation de l'audio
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
    """Fonction principale améliorée pour le traitement audio."""
    language_codes = {
        "Fongbe": "fon",
        "Yoruba": "yor",
        "Français": "fr",
        "Anglais": "en"
    }
    
    if audio is None:
        return None, "Aucun audio détecté"
    
    try:
        # Sauvegarde temporaire de l'audio
        temp_audio = "temp_recording.wav"
        scipy.io.wavfile.write(temp_audio, rate=audio[0], data=audio[1])
        
        lang_code = language_codes[language]
        
        if lang_code in ["fon", "yor"]:
            # Pour les langues locales
            transcription = transcribe_audio(temp_audio, lang_code)
            
            if "erreur" in transcription.lower():
                return None, transcription
            
            english_text = translate_text(transcription, lang_code, "en")
            response_english = generate_response(english_text, "en")
            final_response = translate_text(response_english, "en", lang_code)
            
            audio_response = text_to_speech(final_response, lang_code)
            
            output_text = f"""
            Transcription: {transcription}
            
            Réponse: {final_response}
            """
            
            return audio_response, output_text
            
        else:
            # Pour français et anglais
            transcription = transcribe_audio(temp_audio, lang_code)
            
            if "erreur" in transcription.lower():
                return None, transcription
                
            response = generate_response(transcription, lang_code)
            
            output_text = f"""
            Transcription: {transcription}
            
            Réponse: {response}
            """
            
            return None, output_text
            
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
    """Création de l'interface Gradio avec gestion améliorée."""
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