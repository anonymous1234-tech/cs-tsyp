# text_to_audio.py
import pyttsx3
import tempfile
import os

class TextToAudioConverter:
    def __init__(self):
        """
        Initialize text-to-speech engine
        """
        self.engine = pyttsx3.init()
        
        # Configure voice properties
        self.engine.setProperty('rate', 150)  # Speed percent
        self.engine.setProperty('volume', 0.9)  # Volume 0-1
    
    def convert_text_to_audio(self, text, output_path=None):
        """
        Convert text to audio file
        """
        try:
            if output_path is None:
                # Create temporary file
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
                output_path = temp_file.name
                temp_file.close()
            
            # Save to file
            self.engine.save_to_file(text, output_path)
            self.engine.runAndWait()
            
            return {
                "success": True,
                "audio_file_path": output_path
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def get_available_voices(self):
        """
        Get list of available voices
        """
        voices = self.engine.getProperty('voices')
        return [{"id": voice.id, "name": voice.name} for voice in voices]

# Test function
def test_text_to_audio():
    converter = TextToAudioConverter()
    
    test_text = "How to talk about daily routines? My daily routine is nothing special. I usually wake up early around 7 a.m. Breakfast is not important to me, so I usually only drink a cup of coffee. Sometimes, though, I will have an apple. Breakfast is followed by a shower. After I get dressed, I go to work. Work is always the same during the morning. I respond to emails and set up meetings. Around lunchtime, I start to feel really hungry. Often, my friends and I meet at a cafe to have lunch together. When dinner time comes around, however, I cook dinner at home. After dinner, I take my dog for a walk to the park. We can usually see the sunset, which is quite beautiful. I watch TV series or movies at night. There is nothing like a good movie before bed. I sleep at 10 p.m. and then start the whole routine over again the next day."
    output_path = "test_output.wav"
    
    result = converter.convert_text_to_audio(test_text, output_path)
    print("Text to Audio Test Result:")
    print(f"Success: {result['success']}")
    print(f"Audio file: {result.get('audio_file_path', '')}")
    
    # List available voices
    voices = converter.get_available_voices()
    print("Available voices:")
    for voice in voices:
        print(f" - {voice['name']}")

if __name__ == "__main__":
    test_text_to_audio()