import PyPDF2
import pdfplumber
import os
import re
from typing import Dict, List, Optional
import pytesseract
from pdf2image import convert_from_path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CVTextExtractor:
    def __init__(self):
        self.supported_formats = ['.pdf']
    
    def extract_text_with_pypdf2(self, pdf_path: str) -> str:
        """Extract text using PyPDF2 (works for text-based PDFs)"""
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
            return text.strip()
        except Exception as e:
            logger.error(f"PyPDF2 extraction failed: {e}")
            return ""
    
    def extract_text_with_pdfplumber(self, pdf_path: str) -> str:
        """Extract text using pdfplumber (better for many PDFs)"""
        try:
            text = ""
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text.strip()
        except Exception as e:
            logger.error(f"PDFPlumber extraction failed: {e}")
            return ""
    
    def extract_text_with_ocr(self, pdf_path: str) -> str:
        """Extract text using OCR (for scanned PDFs)"""
        try:
            text = ""
            # Convert PDF to images
            images = convert_from_path(pdf_path, dpi=300)
            
            for i, image in enumerate(images):
                # Use pytesseract to do OCR on the image
                page_text = pytesseract.image_to_string(image, lang='eng')
                text += f"--- Page {i+1} ---\n{page_text}\n"
            
            return text.strip()
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return ""
    
    def extract_cv_sections(self, text: str) -> Dict[str, str]:
        """Extract common CV sections"""
        sections = {
            'personal_info': '',
            'education': '',
            'experience': '',
            'skills': '',
            'projects': '',
            'certifications': ''
        }
        
        # Common section headers pattern
        patterns = {
            'personal_info': r'(?:contact|personal|info|details)',
            'education': r'(?:education|academic|qualifications)',
            'experience': r'(?:experience|work\s*history|employment)',
            'skills': r'(?:skills|technical\s*skills|competencies)',
            'projects': r'(?:projects|portfolio)',
            'certifications': r'(?:certifications|certificates)'
        }
        
        lines = text.split('\n')
        current_section = 'personal_info'
        
        for line in lines:
            line_lower = line.lower().strip()
            
            # Check if this line starts a new section
            section_found = False
            for section, pattern in patterns.items():
                if re.search(pattern, line_lower) and len(line) < 100:  # Avoid matching in paragraph text
                    current_section = section
                    section_found = True
                    break
            
            # Add line to current section if it's not empty
            if line.strip() and not section_found:
                sections[current_section] += line + '\n'
        
        # Clean up sections
        for section in sections:
            sections[section] = sections[section].strip()
        
        return sections
    
    def extract_text_from_pdf(self, pdf_path: str, use_ocr: bool = False) -> Dict:
        """Main method to extract text from PDF CV"""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        if not pdf_path.lower().endswith('.pdf'):
            raise ValueError("File must be a PDF")
        
        logger.info(f"Processing CV: {pdf_path}")
        
        # Try different extraction methods
        text = ""
        
        if use_ocr:
            logger.info("Using OCR method")
            text = self.extract_text_with_ocr(pdf_path)
        else:
            # First try pdfplumber
            text = self.extract_text_with_pdfplumber(pdf_path)
            
            # If that fails or returns little text, try PyPDF2
            if not text or len(text.strip()) < 50:
                logger.info("PDFPlumber returned little text, trying PyPDF2")
                text = self.extract_text_with_pypdf2(pdf_path)
            
            # If still little text, try OCR
            if not text or len(text.strip()) < 50:
                logger.info("Text-based extraction failed, trying OCR")
                text = self.extract_text_with_ocr(pdf_path)
        
        # Extract structured sections
        sections = self.extract_cv_sections(text)
        
        result = {
            'file_path': pdf_path,
            'full_text': text,
            'sections': sections,
            'extraction_success': len(text.strip()) > 0
        }
        
        return result
    
    def batch_process_cvs(self, folder_path: str) -> List[Dict]:
        """Process multiple CV PDFs in a folder"""
        results = []
        
        if not os.path.exists(folder_path):
            raise FileNotFoundError(f"Folder not found: {folder_path}")
        
        for filename in os.listdir(folder_path):
            if filename.lower().endswith('.pdf'):
                pdf_path = os.path.join(folder_path, filename)
                try:
                    result = self.extract_text_from_pdf(pdf_path)
                    results.append(result)
                    logger.info(f"Successfully processed: {filename}")
                except Exception as e:
                    logger.error(f"Failed to process {filename}: {e}")
                    results.append({
                        'file_path': pdf_path,
                        'error': str(e),
                        'extraction_success': False
                    })
        
        return results

def main():
    """Example usage of the CV Text Extractor"""
    extractor = CVTextExtractor()
    
    # Single file processing
    pdf_file = "cv.pdf"  # Replace with your PDF file path
    
    if os.path.exists(pdf_file):
        result = extractor.extract_text_from_pdf(pdf_file)
        
        print("=" * 50)
        print("CV TEXT EXTRACTION RESULTS")
        print("=" * 50)
        print(f"File: {result['file_path']}")
        print(f"Extraction Successful: {result['extraction_success']}")
        print("\nFULL TEXT:")
        print("-" * 30)
        print(result['full_text'][:1000] + "..." if len(result['full_text']) > 1000 else result['full_text'])
        
        print("\nEXTRACTED SECTIONS:")
        print("-" * 30)
        for section, content in result['sections'].items():
            if content:
                print(f"\n{section.upper()}:")
                print(content[:500] + "..." if len(content) > 500 else content)
    
    else:
        print(f"File {pdf_file} not found. Please update the file path.")
        
        # Example for batch processing
        folder_path = "cv_folder"  # Replace with your folder path
        if os.path.exists(folder_path):
            print(f"\nProcessing all PDFs in: {folder_path}")
            results = extractor.batch_process_cvs(folder_path)
            
            for result in results:
                print(f"\nFile: {result['file_path']}")
                print(f"Characters extracted: {len(result.get('full_text', ''))}")

if __name__ == "__main__":
    main()