# test_apis.py
import requests
import os

def test_audio_to_text_api():
    """Test audio to text API"""
    url = "http://localhost:9000/audio-to-text/"
    
    # Replace with path to your test audio file
    audio_file_path = "aud.wav"
    
    if os.path.exists(audio_file_path):
        with open(audio_file_path, 'rb') as f:
            files = {'file': (audio_file_path, f, 'audio/wav')}
            response = requests.post(url, files=files)
        
        print("Audio to Text API Test:")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
    else:
        print(f"Test audio file not found: {audio_file_path}")

def test_text_to_audio_api():
    """Test text to audio API"""
    url = "http://localhost:9000/text-to-audio/"
    
    test_text = "Hello, this is a test of the text to audio API conversion."
    
    data = {'text': test_text}
    response = requests.post(url, data=data)
    
    print("\nText to Audio API Test:")
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        # Save the audio file
        with open("api_test_output.wav", 'wb') as f:
            f.write(response.content)
        print("Audio file saved as 'api_test_output.wav'")
    else:
        print(f"Error: {response.text}")

if __name__ == "__main__":
    # Start the FastAPI server first, then run these tests
    test_audio_to_text_api()
    test_text_to_audio_api()