from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import uuid
import json
import logging
from typing import List, Optional
import asyncio

# Import your existing classes
from all import UniversalCVTextExtractor  # Make sure your main file is named all.py

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="CV Text Extraction API",
    description="API for extracting and categorizing text from CVs/Resumes with language detection",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the extractor
extractor = UniversalCVTextExtractor()

# Temporary storage for uploaded files
UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/")
async def root():
    return {"message": "CV Text Extraction API is running!", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "CV Text Extraction"}

@app.post("/extract-cv")
async def extract_cv(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF CV file"),
    use_ocr: bool = False
):
    """
    Extract text and structured information from a CV PDF file
    """
    try:
        # Validate file type
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are supported")
        
        # Generate unique filename
        file_id = str(uuid.uuid4())
        temp_file_path = os.path.join(UPLOAD_DIR, f"{file_id}_{file.filename}")
        
        # Save uploaded file
        with open(temp_file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        logger.info(f"Processing file: {file.filename} (ID: {file_id})")
        
        # Extract text using your existing system
        result = extractor.extract_text_from_pdf(temp_file_path, use_ocr=use_ocr)
        
        # Schedule file cleanup
        background_tasks.add_task(cleanup_file, temp_file_path)
        
        # Return the result
        return JSONResponse(
            status_code=200,
            content=result
        )
        
    except Exception as e:
        logger.error(f"Error processing file {file.filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing CV: {str(e)}")

@app.post("/extract-cv-batch")
async def extract_cv_batch(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(..., description="Multiple PDF CV files"),
    use_ocr: bool = False,
    output_format: str = "json"
):
    """
    Process multiple CV PDF files in batch
    """
    try:
        results = []
        temp_files = []
        
        for file in files:
            # Validate file type
            if not file.filename.lower().endswith('.pdf'):
                continue
            
            # Generate unique filename
            file_id = str(uuid.uuid4())
            temp_file_path = os.path.join(UPLOAD_DIR, f"{file_id}_{file.filename}")
            temp_files.append(temp_file_path)
            
            # Save uploaded file
            with open(temp_file_path, "wb") as buffer:
                content = await file.read()
                buffer.write(content)
            
            logger.info(f"Processing batch file: {file.filename}")
            
            try:
                # Extract text using your existing system
                result = extractor.extract_text_from_pdf(temp_file_path, use_ocr=use_ocr)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing {file.filename}: {str(e)}")
                results.append({
                    "file_name": file.filename,
                    "error": str(e),
                    "extraction_success": False
                })
        
        # Schedule file cleanup
        for temp_file in temp_files:
            background_tasks.add_task(cleanup_file, temp_file)
        
        # Save batch results if requested
        if output_format == "json" and results:
            batch_id = str(uuid.uuid4())
            batch_file = os.path.join(UPLOAD_DIR, f"batch_{batch_id}_results.json")
            with open(batch_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            background_tasks.add_task(cleanup_file, batch_file)
        
        return {
            "batch_id": batch_id if 'batch_id' in locals() else None,
            "total_files": len(files),
            "successful_extractions": sum(1 for r in results if r.get('extraction_success', False)),
            "results": results
        }
        
    except Exception as e:
        logger.error(f"Error in batch processing: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch processing error: {str(e)}")

@app.post("/extract-from-folder")
async def extract_from_folder(
    folder_path: str,
    use_ocr: bool = False,
    output_format: str = "json"
):
    """
    Process all PDF files in a specified folder
    """
    try:
        if not os.path.exists(folder_path):
            raise HTTPException(status_code=404, detail="Folder not found")
        
        # Use your existing batch processing method
        results = extractor.batch_process_cvs(folder_path, output_format)
        
        return {
            "folder_path": folder_path,
            "total_files_processed": len(results),
            "successful_extractions": sum(1 for r in results if r.get('extraction_success', False)),
            "results_available_in": f"{folder_path}/cv_extraction_results_universal.{output_format}"
        }
        
    except Exception as e:
        logger.error(f"Error processing folder {folder_path}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Folder processing error: {str(e)}")

@app.get("/extraction-status/{file_id}")
async def get_extraction_status(file_id: str):
    """
    Check status of a previous extraction (for async operations)
    """
    # This could be extended to track async job status
    return {"status": "completed", "file_id": file_id}

def cleanup_file(file_path: str):
    """
    Clean up temporary files
    """
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Cleaned up temporary file: {file_path}")
    except Exception as e:
        logger.warning(f"Could not clean up file {file_path}: {str(e)}")

# Background task to periodically clean old temp files
@app.on_event("startup")
async def startup_event():
    """Clean up old temporary files on startup"""
    try:
        for filename in os.listdir(UPLOAD_DIR):
            file_path = os.path.join(UPLOAD_DIR, filename)
            if os.path.isfile(file_path):
                os.remove(file_path)
        logger.info("Cleaned up temporary upload directory")
    except Exception as e:
        logger.warning(f"Could not clean upload directory: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Enable auto-reload during development
        log_level="info"
    )