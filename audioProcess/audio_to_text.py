import whisper
import tempfile
import os

class AudioToTextConverter:
    def __init__(self, model_size="base"):
        """
        Initialize Whisper model
        model_size: "tiny", "base", "small", "medium", "large"
        """
        self.model = whisper.load_model(model_size)
    
    def convert_audio_to_text(self, audio_file_path):
        """
        Convert audio file to text using Whisper
        """
        try:
            # Transcribe audio
            result = self.model.transcribe(audio_file_path)
            return {
                "success": True,
                "text": result["text"],
                "language": result.get("language", "unknown")
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

# Test function
def test_audio_to_text():
    converter = AudioToTextConverter()
    
    # You need to provide a test audio file
    test_audio_path = "aud.wav"  # Replace with your test file
    output_file = "test_result.txt"  # Output text file
    
    if os.path.exists(test_audio_path):
        result = converter.convert_audio_to_text(test_audio_path)
        
        # Print to console
        print("Audio to Text Test Result:")
        print(f"Success: {result['success']}")
        print(f"Text: {result.get('text', '')}")
        print(f"Language: {result.get('language', '')}")
        
        # Save to text file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("Audio to Text Test Result:\n")
            f.write("=" * 30 + "\n")
            f.write(f"Success: {result['success']}\n")
            f.write(f"Language: {result.get('language', '')}\n")
            f.write(f"Text:\n{result.get('text', '')}\n")
        
        print(f"\nResult saved to: {output_file}")
        
    else:
        error_msg = f"Test audio file not found: {test_audio_path}"
        print(error_msg)
        
        # Save error to file as well
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(error_msg)

if __name__ == "__main__":
    test_audio_to_text()