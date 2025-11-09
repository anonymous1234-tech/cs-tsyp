# fastapi_app.py
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import tempfile
import uuid
from audio_to_text import AudioToTextConverter
from text_to_audio import TextToAudioConverter

app = FastAPI(title="Audio Text Converter API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize converters
audio_to_text_converter = AudioToTextConverter()
text_to_audio_converter = TextToAudioConverter()

@app.get("/")
async def root():
    return {"message": "Audio Text Converter API"}

@app.post("/audio-to-text/")
async def convert_audio_to_text_api(file: UploadFile = File(...)):
    """
    Convert uploaded audio file to text
    """
    try:
        # Validate file type
        if not file.content_type.startswith('audio/'):
            raise HTTPException(status_code=400, detail="File must be an audio file")
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
            # Write uploaded file to temporary file
            content = await file.read()
            temp_file.write(content)
            temp_path = temp_file.name
        
        # Convert audio to text
        result = audio_to_text_converter.convert_audio_to_text(temp_path)
        
        # Clean up temporary file
        os.unlink(temp_path)
        
        if not result["success"]:
            raise HTTPException(status_code=500, detail=result["error"])
        
        return {
            "status": "success",
            "text": result["text"],
            "language": result["language"]
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/text-to-audio/")
async def convert_text_to_audio_api(text: str = Form(...)):
    """
    Convert text to audio file
    """
    try:
        if not text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        # Generate unique filename
        filename = f"audio_{uuid.uuid4().hex}.wav"
        output_path = os.path.join(tempfile.gettempdir(), filename)
        
        # Convert text to audio
        result = text_to_audio_converter.convert_text_to_audio(text, output_path)
        
        if not result["success"]:
            raise HTTPException(status_code=500, detail=result["error"])
        
        # Return the audio file
        return FileResponse(
            path=result["audio_file_path"],
            media_type='audio/wav',
            filename=f"converted_audio.wav"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/voices/")
async def get_available_voices():
    """
    Get available TTS voices
    """
    try:
        voices = text_to_audio_converter.get_available_voices()
        return {"voices": voices}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9000)