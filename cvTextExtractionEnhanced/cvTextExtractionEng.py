import PyPDF2
import pdfplumber
import os
import re
from typing import Dict, List, Optional, Tuple, Any
import pytesseract
from pdf2image import convert_from_path
import logging
import json
from dataclasses import dataclass
import spacy
from collections import defaultdict
import pandas as pd

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class CVSection:
    name: str
    content: str
    confidence: float
    start_line: int
    end_line: int

class AdaptiveCVTextExtractor:
    def __init__(self, config_path: Optional[str] = None):
        self.supported_formats = ['.pdf']
        self.nlp = self._load_spacy_model()
        self.section_patterns = self._load_section_patterns(config_path)
        self.contact_patterns = self._load_contact_patterns()
        
    def _load_spacy_model(self):
        """Load spaCy model for NLP processing"""
        try:
            return spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found. Install with: python -m spacy download en_core_web_sm")
            return None

    def _load_section_patterns(self, config_path: Optional[str] = None) -> Dict[str, List[str]]:
        """Load section patterns from config file or use defaults"""
        default_patterns = {
            'personal_info': [
                r'(?i)^\s*(contact\s*(info|information|details)?|personal\s*(info|information|details)?|about me|profile|summary)$',
                r'(?i)^\s*name\s*$',
                r'(?i)^\s*(email|phone|address|location)$'
            ],
            'education': [
                r'(?i)^\s*(education|academic\s*background|qualifications|academics)$',
                r'(?i)^\s*(university|college|school|degree|coursework)$',
                r'(?i)^\s*(bachelor|master|phd|m\.?sc|b\.?sc|m\.?a|b\.?a)'
            ],
            'experience': [
                r'(?i)^\s*(work\s*experience|professional\s*experience|employment\s*history|career\s*history)$',
                r'(?i)^\s*(experience|work\s*history|job\s*history)$',
                r'(?i)^\s*(internship|placement|volunteer)'
            ],
            'skills': [
                r'(?i)^\s*(technical\s*skills|skills|competencies|expertise)$',
                r'(?i)^\s*(programming\s*languages|frameworks|tools|technologies)$',
                r'(?i)^\s*(languages|soft\s*skills|hard\s*skills)'
            ],
            'projects': [
                r'(?i)^\s*(projects|project\s*portfolio|personal\s*projects)$',
                r'(?i)^\s*(research\s*projects|academic\s*projects)$'
            ],
            'certifications': [
                r'(?i)^\s*(certifications|certificates|licenses)$',
                r'(?i)^\s*(awards|honors|achievements)$'
            ],
            'publications': [
                r'(?i)^\s*(publications|papers|research\s*papers)$'
            ],
            'languages': [
                r'(?i)^\s*(languages|language\s*skills)$'
            ],
            'references': [
                r'(?i)^\s*(references|referees)$'
            ]
        }
        
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    custom_patterns = json.load(f)
                # Merge with defaults
                for key, patterns in custom_patterns.items():
                    if key in default_patterns:
                        default_patterns[key].extend(patterns)
                    else:
                        default_patterns[key] = patterns
                logger.info(f"Loaded custom patterns from {config_path}")
            except Exception as e:
                logger.warning(f"Failed to load custom patterns: {e}")
        
        return default_patterns

    def _load_contact_patterns(self) -> Dict[str, List[str]]:
        """Patterns for extracting contact information"""
        return {
            'email': [
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
            ],
            'phone': [
                r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}',
                r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b'
            ],
            'linkedin': [
                r'(https?://)?(www\.)?linkedin\.com/(in|company)/[A-Za-z0-9-]+',
                r'linkedin\.com/(in|company)/[A-Za-z0-9-]+'
            ],
            'github': [
                r'(https?://)?(www\.)?github\.com/[A-Za-z0-9-]+',
                r'github\.com/[A-Za-z0-9-]+'
            ]
        }

    def extract_text_with_pypdf2(self, pdf_path: str) -> str:
        """Extract text using PyPDF2"""
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += f"--- Page {page_num + 1} ---\n{page_text}\n"
            return text.strip()
        except Exception as e:
            logger.error(f"PyPDF2 extraction failed: {e}")
            return ""

    def extract_text_with_pdfplumber(self, pdf_path: str) -> Tuple[str, List[Dict]]:
        """Extract text using pdfplumber with layout information"""
        try:
            text = ""
            layout_info = []
            
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += f"--- Page {page_num + 1} ---\n{page_text}\n"
                    
                    # Extract layout information for advanced parsing
                    chars = page.chars
                    if chars:
                        layout_info.append({
                            'page': page_num + 1,
                            'characters': chars,
                            'width': page.width,
                            'height': page.height
                        })
            
            return text.strip(), layout_info
        except Exception as e:
            logger.error(f"PDFPlumber extraction failed: {e}")
            return "", []

    def extract_text_with_ocr(self, pdf_path: str) -> str:
        """Extract text using OCR with improved preprocessing"""
        try:
            text = ""
            images = convert_from_path(pdf_path, dpi=300, poppler_path=self._get_poppler_path())
            
            for i, image in enumerate(images):
                # Configure OCR for better results
                custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789@.-_/():, '
                page_text = pytesseract.image_to_string(image, lang='eng', config=custom_config)
                text += f"--- Page {i+1} ---\n{page_text}\n"
            
            return text.strip()
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return ""

    def _get_poppler_path(self) -> Optional[str]:
        """Get poppler path for different OS"""
        if os.name == 'nt':  # Windows
            possible_paths = [
                r"C:\Program Files\poppler-23.11.0\Library\bin",
                r"C:\poppler\bin"
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    return path
        return None

    def preprocess_text(self, text: str) -> List[str]:
        """Preprocess text for better section detection"""
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Remove page markers and excessive whitespace
            line = re.sub(r'--- Page \d+ ---', '', line)
            line = re.sub(r'\s+', ' ', line).strip()
            
            if line and len(line) > 1:  # Filter out very short lines
                cleaned_lines.append(line)
        
        return cleaned_lines

    def detect_sections_advanced(self, lines: List[str]) -> List[CVSection]:
        """Advanced section detection using multiple strategies"""
        sections = []
        current_section = CVSection('header', '', 1.0, 0, 0)
        
        for i, line in enumerate(lines):
            line_stripped = line.strip()
            if not line_stripped:
                continue
            
            # Check if this line is a section header
            section_match = self._classify_line_as_section(line_stripped)
            
            if section_match:
                # Save current section
                if current_section.content.strip():
                    current_section.end_line = i - 1
                    sections.append(current_section)
                
                # Start new section
                current_section = CVSection(
                    name=section_match['section'],
                    content=line_stripped + '\n',
                    confidence=section_match['confidence'],
                    start_line=i,
                    end_line=i
                )
            else:
                # Continue current section
                current_section.content += line_stripped + '\n'
        
        # Add the last section
        if current_section.content.strip():
            current_section.end_line = len(lines) - 1
            sections.append(current_section)
        
        return sections

    def _classify_line_as_section(self, line: str) -> Optional[Dict[str, Any]]:
        """Classify if a line is a section header"""
        line_lower = line.lower()
        
        # Check length and formatting clues
        is_short = len(line) < 80
        has_uppercase = line.upper() == line or any(word.istitle() for word in line.split())
        has_colon = line.endswith(':')
        
        # Score based on patterns
        best_section = None
        best_confidence = 0.0
        
        for section, patterns in self.section_patterns.items():
            for pattern in patterns:
                if re.search(pattern, line_lower):
                    confidence = 0.7
                    
                    # Boost confidence for formatting clues
                    if is_short:
                        confidence += 0.1
                    if has_uppercase:
                        confidence += 0.1
                    if has_colon:
                        confidence += 0.1
                    
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_section = section
        
        if best_section and best_confidence > 0.5:
            return {'section': best_section, 'confidence': best_confidence}
        
        return None

    def extract_contact_info(self, text: str) -> Dict[str, List[str]]:
        """Extract contact information using patterns"""
        contact_info = defaultdict(list)
        
        for info_type, patterns in self.contact_patterns.items():
            for pattern in patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for match in matches:
                    if isinstance(match, tuple):
                        # Take the full match from group 0
                        contact_info[info_type].append(match[0])
                    else:
                        contact_info[info_type].append(match)
        
        # Deduplicate
        for key in contact_info:
            contact_info[key] = list(set(contact_info[key]))
        
        return dict(contact_info)

    def extract_structured_education(self, education_text: str) -> List[Dict]:
        """Extract structured education information"""
        education_entries = []
        lines = education_text.split('\n')
        
        current_entry = {}
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Look for degree patterns
            degree_patterns = [
                r'(?i)(bachelor|master|phd|m\.?sc|b\.?sc|m\.?a|b\.?a|diploma|certificate)',
                r'(?i)(university|college|institute|school)',
                r'\b(20\d{2})\s*[-–]\s*(20\d{2}|present|current)\b'
            ]
            
            if any(re.search(pattern, line) for pattern in degree_patterns):
                if current_entry:
                    education_entries.append(current_entry)
                current_entry = {'raw_text': line}
            elif current_entry:
                current_entry['raw_text'] += ' ' + line
        
        if current_entry:
            education_entries.append(current_entry)
        
        return education_entries

    def extract_structured_experience(self, experience_text: str) -> List[Dict]:
        """Extract structured experience information"""
        experience_entries = []
        lines = experience_text.split('\n')
        
        current_entry = {}
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Look for date patterns and company names
            date_pattern = r'\b(20\d{2})\s*[-–]\s*(20\d{2}|present|current|now)\b'
            company_patterns = [
                r'(?i)(inc|corp|llc|gmbh|company|technologies|solutions)',
                r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Inc|Corp|LLC|GmbH)'
            ]
            
            if re.search(date_pattern, line) or any(re.search(pattern, line) for pattern in company_patterns):
                if current_entry:
                    experience_entries.append(current_entry)
                current_entry = {'raw_text': line}
            elif current_entry:
                current_entry['raw_text'] += ' ' + line
        
        if current_entry:
            experience_entries.append(current_entry)
        
        return experience_entries

    def extract_text_from_pdf(self, pdf_path: str, use_ocr: bool = False) -> Dict:
        """Main method to extract text from PDF CV"""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        if not pdf_path.lower().endswith('.pdf'):
            raise ValueError("File must be a PDF")
        
        logger.info(f"Processing CV: {pdf_path}")
        
        # Try different extraction methods
        full_text = ""
        layout_info = []
        
        if use_ocr:
            logger.info("Using OCR method")
            full_text = self.extract_text_with_ocr(pdf_path)
        else:
            # Try pdfplumber first with layout info
            full_text, layout_info = self.extract_text_with_pdfplumber(pdf_path)
            
            # Fallback strategies
            if not full_text or len(full_text.strip()) < 100:
                logger.info("PDFPlumber returned little text, trying PyPDF2")
                full_text = self.extract_text_with_pypdf2(pdf_path)
            
            if not full_text or len(full_text.strip()) < 100:
                logger.info("Text-based extraction failed, trying OCR")
                full_text = self.extract_text_with_ocr(pdf_path)
        
        # Preprocess and extract sections
        cleaned_lines = self.preprocess_text(full_text)
        sections = self.detect_sections_advanced(cleaned_lines)
        
        # Organize sections by type
        organized_sections = defaultdict(str)
        for section in sections:
            organized_sections[section.name] += section.content + '\n'
        
        # Extract contact information
        contact_info = self.extract_contact_info(full_text)
        
        # Extract structured information
        structured_education = self.extract_structured_education(organized_sections.get('education', ''))
        structured_experience = self.extract_structured_experience(organized_sections.get('experience', ''))
        
        result = {
            'file_path': pdf_path,
            'full_text': full_text,
            'sections': dict(organized_sections),
            'contact_info': contact_info,
            'structured_data': {
                'education': structured_education,
                'experience': structured_experience
            },
            'extraction_metadata': {
                'total_characters': len(full_text),
                'total_sections': len(sections),
                'section_names': [s.name for s in sections],
                'has_layout_info': len(layout_info) > 0
            },
            'extraction_success': len(full_text.strip()) > 50
        }
        
        return result

    def batch_process_cvs(self, folder_path: str, output_format: str = 'json') -> List[Dict]:
        """Process multiple CV PDFs in a folder with output options"""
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
        
        # Save results if requested
        if output_format == 'json':
            output_file = os.path.join(folder_path, 'cv_extraction_results.json')
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            logger.info(f"Results saved to {output_file}")
        
        elif output_format == 'csv':
            # Create a flattened version for CSV
            flattened_data = []
            for result in results:
                if result.get('extraction_success'):
                    flat_result = {
                        'file_name': os.path.basename(result['file_path']),
                        'total_chars': result['extraction_metadata']['total_characters'],
                        'email': '; '.join(result['contact_info'].get('email', [])),
                        'phone': '; '.join(result['contact_info'].get('phone', [])),
                        'education_entries': len(result['structured_data']['education']),
                        'experience_entries': len(result['structured_data']['experience'])
                    }
                    flattened_data.append(flat_result)
            
            if flattened_data:
                df = pd.DataFrame(flattened_data)
                output_file = os.path.join(folder_path, 'cv_extraction_results.csv')
                df.to_csv(output_file, index=False)
                logger.info(f"Results saved to {output_file}")
        
        return results

def main():
    """Example usage of the Adaptive CV Text Extractor"""
    extractor = AdaptiveCVTextExtractor()
    
    # Single file processing
    pdf_file = "MouhibFarhat.pdf"  # Replace with your PDF file path
    
    if os.path.exists(pdf_file):
        result = extractor.extract_text_from_pdf(pdf_file)
        
        print("=" * 60)
        print("ADAPTIVE CV TEXT EXTRACTION RESULTS")
        print("=" * 60)
        print(f"File: {result['file_path']}")
        print(f"Extraction Successful: {result['extraction_success']}")
        print(f"Total Characters: {result['extraction_metadata']['total_characters']}")
        
        print("\nCONTACT INFORMATION:")
        print("-" * 30)
        for info_type, values in result['contact_info'].items():
            if values:
                print(f"{info_type.upper()}: {', '.join(values)}")
        
        print("\nDETECTED SECTIONS:")
        print("-" * 30)
        for section, content in result['sections'].items():
            if content.strip():
                print(f"\n{section.upper()} ({len(content)} chars):")
                preview = content[:300] + "..." if len(content) > 300 else content
                print(preview)
        
        print("\nSTRUCTURED EDUCATION:")
        print("-" * 30)
        for i, edu in enumerate(result['structured_data']['education']):
            print(f"{i+1}. {edu.get('raw_text', '')[:100]}...")
        
        print("\nSTRUCTURED EXPERIENCE:")
        print("-" * 30)
        for i, exp in enumerate(result['structured_data']['experience']):
            print(f"{i+1}. {exp.get('raw_text', '')[:100]}...")
    
    else:
        print(f"File {pdf_file} not found.")
        
        # Example for batch processing
        folder_path = "cv_folder"
        if os.path.exists(folder_path):
            print(f"\nProcessing all PDFs in: {folder_path}")
            results = extractor.batch_process_cvs(folder_path, output_format='json')
            
            successful = sum(1 for r in results if r.get('extraction_success', False))
            print(f"\nProcessed {len(results)} files, {successful} successful")

if __name__ == "__main__":
    main()