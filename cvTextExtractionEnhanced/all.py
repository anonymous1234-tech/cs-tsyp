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
import requests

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

class AdaptiveCVTextExtractorEnglish:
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

class AdaptiveCVTextExtractorFrench:
    def __init__(self, config_path: Optional[str] = None):
        self.supported_formats = ['.pdf']
        self.nlp = self._load_spacy_model()
        self.section_patterns = self._load_section_patterns(config_path)
        self.contact_patterns = self._load_contact_patterns()
        
    def _load_spacy_model(self):
        """Load French spaCy model for NLP processing"""
        try:
            return spacy.load("fr_core_news_sm")
        except OSError:
            logger.warning("French spaCy model not found. Install with: python -m spacy download fr_core_news_sm")
            try:
                # Fallback to English model
                return spacy.load("en_core_web_sm")
            except OSError:
                logger.warning("No spaCy model available")
                return None

    def _load_section_patterns(self, config_path: Optional[str] = None) -> Dict[str, List[str]]:
        """Load French section patterns from config file or use defaults"""
        default_patterns = {
            'informations_personnelles': [
                r'(?i)^\s*(coordonnées|informations\s*personnelles|contact|à\s*propos|profil|résumé)$',
                r'(?i)^\s*(nom|prénom|nom\s*et\s*prénom)$',
                r'(?i)^\s*(email|courriel|téléphone|portable|mobile|adresse|lieu|ville)$'
            ],
            'formation': [
                r'(?i)^\s*(formation|études|parcours\s*académique|diplômes|qualifications)$',
                r'(?i)^\s*(université|école|collège|diplôme|cours)$',
                r'(?i)^\s*(baccalauréat|licence|master|maîtrise|doctorat|bts|dut)',
                r'(?i)^\s*(ingénieur|école\s*d\'ingénieur)'
            ],
            'expérience': [
                r'(?i)^\s*(expérience\s*professionnelle|expériences|parcours\s*professionnel)$',
                r'(?i)^\s*(emploi|travail|carrière|postes|emplois\s*occupés)$',
                r'(?i)^\s*(stage|alternance|apprentissage|bénévolat|volontariat)'
            ],
            'compétences': [
                r'(?i)^\s*(compétences|aptitudes|savoirs-faire|expertise)$',
                r'(?i)^\s*(compétences\s*techniques|compétences\s*professionnelles)$',
                r'(?i)^\s*(langages\s*de\s*programmation|frameworks|outils|technologies)$',
                r'(?i)^\s*(compétences\s*linguistiques|langues|compétences\s*relationnelles)'
            ],
            'projets': [
                r'(?i)^\s*(projets|réalisations|portfolio|projets\s*personnels)$',
                r'(?i)^\s*(projets\s*académiques|projets\s*scolaires)$'
            ],
            'certifications': [
                r'(?i)^\s*(certifications|certificats|attestations)$',
                r'(?i)^\s*(distinctions|prix|récompenses|honneurs)$'
            ],
            'publications': [
                r'(?i)^\s*(publications|articles|recherche)$'
            ],
            'langues': [
                r'(?i)^\s*(langues|compétences\s*linguistiques|langues\s*parlées)$'
            ],
            'centres_d_interet': [
                r'(?i)^\s*(centres\s*d\'intérêt|loisirs|intérêts|activités\s*extra-professionnelles)$'
            ],
            'références': [
                r'(?i)^\s*(références|personnes\s*à\s*contacter)$'
            ]
        }
        
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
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
        """Patterns for extracting French contact information"""
        return {
            'email': [
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
            ],
            'telephone': [
                r'(\+33[\s.-]?[1-9][\s.-]?(\d{2}[\s.-]?){3}\d{2})',
                r'(0[1-9][\s.-]?(\d{2}[\s.-]?){3}\d{2})',
                r'\b\d{2}[\s.-]?\d{2}[\s.-]?\d{2}[\s.-]?\d{2}[\s.-]?\d{2}\b'
            ],
            'linkedin': [
                r'(https?://)?(www\.)?linkedin\.com/(in|company)/[A-Za-z0-9-]+',
                r'linkedin\.com/(in|company)/[A-Za-z0-9-]+'
            ],
            'github': [
                r'(https?://)?(www\.)?github\.com/[A-Za-z0-9-]+',
                r'github\.com/[A-Za-z0-9-]+'
            ],
            'site_web': [
                r'(https?://)?(www\.)?[a-zA-Z0-9-]+\.[a-zA-Z]{2,}',
                r'\b[a-zA-Z0-9-]+\.(com|fr|org|net|io)\b'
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
        """Extract text using OCR with French language support"""
        try:
            text = ""
            images = convert_from_path(pdf_path, dpi=300, poppler_path=self._get_poppler_path())
            
            for i, image in enumerate(images):
                # Configure OCR for French text
                custom_config = r'--oem 3 --psm 6 -l fra -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzÀÂÆÇÉÈÊËÎÏÔŒÙÛÜŸàâæçéèêëîïôœùûüÿ0123456789@.-_/():, '
                page_text = pytesseract.image_to_string(image, lang='fra', config=custom_config)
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
        """Preprocess text for better section detection with French characters"""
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
        """Advanced section detection using multiple strategies for French"""
        sections = []
        current_section = CVSection('en_tête', '', 1.0, 0, 0)
        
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
        """Classify if a line is a section header for French CVs"""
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
        """Extract structured education information for French CVs"""
        education_entries = []
        lines = education_text.split('\n')
        
        current_entry = {}
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Look for French degree patterns and educational institutions
            degree_patterns = [
                r'(?i)(baccalauréat|bac|licence|master|maîtrise|doctorat|bts|dut|deug)',
                r'(?i)(ingénieur|école\s*d\'ingénieur|école\s*de\s*commerce|business\s*school)',
                r'(?i)(université|école|collège|institut|faculté)',
                r'\b(20\d{2})\s*[-–]\s*(20\d{2}|présent|actuel|en\s*cours)\b'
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
        """Extract structured experience information for French CVs"""
        experience_entries = []
        lines = experience_text.split('\n')
        
        current_entry = {}
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Look for French date patterns and company names
            date_pattern = r'\b(20\d{2})\s*[-–]\s*(20\d{2}|présent|actuel|maintenant)\b'
            company_patterns = [
                r'(?i)(sas|sarl|eurl|sa|sarl|eurl|gmbh|société|entreprise)',
                r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:SAS|SARL|SA|EURL)'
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

    def extract_french_specific_info(self, text: str) -> Dict[str, Any]:
        """Extract information specific to French CVs"""
        info = {}
        
        # Look for French driving license
        permis_patterns = [
            r'(?i)(permis\s*de\s*conduire|permis\s*[a-b])',
            r'(?i)(catégorie\s*[a-b])'
        ]
        permis_matches = []
        for pattern in permis_patterns:
            permis_matches.extend(re.findall(pattern, text))
        if permis_matches:
            info['permis_conduire'] = list(set(permis_matches))
        
        # Look for French status (CDI, CDD, etc.)
        status_patterns = [
            r'(?i)(cdi|cdd|stage|alternance|apprentissage|indépendant|freelance)'
        ]
        status_matches = []
        for pattern in status_patterns:
            status_matches.extend(re.findall(pattern, text))
        if status_matches:
            info['statut_professionnel'] = list(set(status_matches))
        
        return info

    def extract_text_from_pdf(self, pdf_path: str, use_ocr: bool = False) -> Dict:
        """Main method to extract text from French PDF CV"""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        if not pdf_path.lower().endswith('.pdf'):
            raise ValueError("File must be a PDF")
        
        logger.info(f"Processing French CV: {pdf_path}")
        
        # Try different extraction methods
        full_text = ""
        layout_info = []
        
        if use_ocr:
            logger.info("Using OCR method with French language")
            full_text = self.extract_text_with_ocr(pdf_path)
        else:
            # Try pdfplumber first with layout info
            full_text, layout_info = self.extract_text_with_pdfplumber(pdf_path)
            
            # Fallback strategies
            if not full_text or len(full_text.strip()) < 100:
                logger.info("PDFPlumber returned little text, trying PyPDF2")
                full_text = self.extract_text_with_pypdf2(pdf_path)
            
            if not full_text or len(full_text.strip()) < 100:
                logger.info("Text-based extraction failed, trying OCR with French")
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
        structured_education = self.extract_structured_education(organized_sections.get('formation', ''))
        structured_experience = self.extract_structured_experience(organized_sections.get('expérience', ''))
        
        # Extract French-specific information
        french_specific_info = self.extract_french_specific_info(full_text)
        
        result = {
            'file_path': pdf_path,
            'full_text': full_text,
            'sections': dict(organized_sections),
            'contact_info': contact_info,
            'structured_data': {
                'formation': structured_education,
                'experience': structured_experience
            },
            'french_specific_info': french_specific_info,
            'extraction_metadata': {
                'total_characters': len(full_text),
                'total_sections': len(sections),
                'section_names': [s.name for s in sections],
                'has_layout_info': len(layout_info) > 0
            },
            'extraction_success': len(full_text.strip()) > 50
        }
        
        return result

class UniversalCVTextExtractor:
    def __init__(self, config_path: Optional[str] = None):
        self.supported_formats = ['.pdf']
        self.eng_extractor = AdaptiveCVTextExtractorEnglish(config_path)
        self.fr_extractor = AdaptiveCVTextExtractorFrench(config_path)
        
    def extract_text_from_pdf(self, pdf_path: str, use_ocr: bool = False) -> Dict:
        """Main method to extract text from PDF CV with language detection"""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        if not pdf_path.lower().endswith('.pdf'):
            raise ValueError("File must be a PDF")
        
        logger.info(f"Processing CV: {pdf_path}")
        
        # First, extract raw text using basic method
        raw_text = self._extract_raw_text(pdf_path, use_ocr)
        
        if not raw_text or len(raw_text.strip()) < 10:
            raise ValueError("Could not extract meaningful text from PDF")
        
        # Detect language using the API
        language = self._detect_language(raw_text)
        
        # Use appropriate extractor based on detected language
        if language == 'fr':
            logger.info("Using French CV extractor")
            result = self.fr_extractor.extract_text_from_pdf(pdf_path, use_ocr)
            result['detected_language'] = 'fr'
        else:
            logger.info("Using English CV extractor")
            result = self.eng_extractor.extract_text_from_pdf(pdf_path, use_ocr)
            result['detected_language'] = 'en'
        
        result['language_detection'] = language
        return result
    
    def _extract_raw_text(self, pdf_path: str, use_ocr: bool = False) -> str:
        """Extract raw text for language detection"""
        try:
            if use_ocr:
                return self._extract_with_ocr_fallback(pdf_path)
            else:
                # Try pdfplumber first
                text, _ = self.eng_extractor.extract_text_with_pdfplumber(pdf_path)
                if not text or len(text.strip()) < 50:
                    text = self.eng_extractor.extract_text_with_pypdf2(pdf_path)
                if not text or len(text.strip()) < 50:
                    text = self._extract_with_ocr_fallback(pdf_path)
                return text
        except Exception as e:
            logger.error(f"Error extracting raw text: {e}")
            return self._extract_with_ocr_fallback(pdf_path)
    
    def _extract_with_ocr_fallback(self, pdf_path: str) -> str:
        """Extract text using OCR as fallback"""
        try:
            text = ""
            images = convert_from_path(pdf_path, dpi=200)
            for i, image in enumerate(images):
                page_text = pytesseract.image_to_string(image, lang='eng+fra')
                text += f"--- Page {i+1} ---\n{page_text}\n"
            return text.strip()
        except Exception as e:
            logger.error(f"OCR fallback failed: {e}")
            return ""
    
    def _detect_language(self, text: str) -> str:
        """Detect language using the local API"""
        try:
            # Prepare the request
            payload = {
                "text": text[:1000]  # Send first 1000 chars for detection
            }
            
            # Send request to language detection API
            response = requests.post(
                "http://localhost:5000/detect",
                json=payload,
                timeout=10
            )
            
            if response.status_code == 200:
                result = response.json()
                detected_lang = result.get('detected_language', {}).get('code', 'en')
                confidence = result.get('detected_language', {}).get('confidence', 0)
                
                logger.info(f"Language detected: {detected_lang} (confidence: {confidence}%)")
                
                # Only use French if confidence is high enough
                if detected_lang == 'fr' and confidence > 70:
                    return 'fr'
                else:
                    return 'en'
            else:
                logger.warning(f"Language detection API returned status {response.status_code}, defaulting to English")
                return 'en'
                
        except Exception as e:
            logger.warning(f"Language detection failed: {e}, defaulting to English")
            return 'en'
    
    def batch_process_cvs(self, folder_path: str, output_format: str = 'json') -> List[Dict]:
        """Process multiple CV PDFs in a folder with language detection"""
        results = []
        
        if not os.path.exists(folder_path):
            raise FileNotFoundError(f"Folder not found: {folder_path}")
        
        for filename in os.listdir(folder_path):
            if filename.lower().endswith('.pdf'):
                pdf_path = os.path.join(folder_path, filename)
                try:
                    result = self.extract_text_from_pdf(pdf_path)
                    results.append(result)
                    logger.info(f"Successfully processed: {filename} (Language: {result['detected_language']})")
                except Exception as e:
                    logger.error(f"Failed to process {filename}: {e}")
                    results.append({
                        'file_path': pdf_path,
                        'error': str(e),
                        'extraction_success': False
                    })
        
        # Save results if requested
        if output_format == 'json':
            output_file = os.path.join(folder_path, 'cv_extraction_results_universal.json')
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            logger.info(f"Results saved to {output_file}")
        
        elif output_format == 'csv':
            flattened_data = []
            for result in results:
                if result.get('extraction_success'):
                    contact_info = result.get('contact_info', {})
                    flat_result = {
                        'file_name': os.path.basename(result['file_path']),
                        'detected_language': result.get('detected_language', 'unknown'),
                        'total_chars': result.get('extraction_metadata', {}).get('total_characters', 0),
                        'email': '; '.join(contact_info.get('email', [])),
                        'phone': '; '.join(contact_info.get('phone', contact_info.get('telephone', []))),
                        'education_entries': len(result.get('structured_data', {}).get('education', result.get('structured_data', {}).get('formation', []))),
                        'experience_entries': len(result.get('structured_data', {}).get('experience', []))
                    }
                    flattened_data.append(flat_result)
            
            if flattened_data:
                df = pd.DataFrame(flattened_data)
                output_file = os.path.join(folder_path, 'cv_extraction_results_universal.csv')
                df.to_csv(output_file, index=False)
                logger.info(f"Results saved to {output_file}")
        
        return results

def main():
    """Example usage of the Universal CV Text Extractor"""
    extractor = UniversalCVTextExtractor()
    
    # Single file processing
    pdf_file = "cveng.pdf"  # Replace with your PDF file path
    
    if os.path.exists(pdf_file):
        result = extractor.extract_text_from_pdf(pdf_file)
        
        print("=" * 60)
        print("UNIVERSAL CV TEXT EXTRACTION RESULTS")
        print("=" * 60)
        print(f"File: {result['file_path']}")
        print(f"Detected Language: {result['detected_language']}")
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
        
        # Handle both English and French structured data keys
        structured_data = result['structured_data']
        education_key = 'education' if 'education' in structured_data else 'formation'
        experience_key = 'experience'
        
        print(f"\nSTRUCTURED {education_key.upper()}:")
        print("-" * 30)
        for i, edu in enumerate(structured_data.get(education_key, [])):
            print(f"{i+1}. {edu.get('raw_text', '')[:100]}...")
        
        print(f"\nSTRUCTURED {experience_key.upper()}:")
        print("-" * 30)
        for i, exp in enumerate(structured_data.get(experience_key, [])):
            print(f"{i+1}. {exp.get('raw_text', '')[:100]}...")
    
    else:
        print(f"File {pdf_file} not found.")
        
        # Example for batch processing
        folder_path = "cv_folder"
        if os.path.exists(folder_path):
            print(f"\nProcessing all PDFs in: {folder_path}")
            results = extractor.batch_process_cvs(folder_path, output_format='json')
            
            successful = sum(1 for r in results if r.get('extraction_success', False))
            languages = defaultdict(int)
            for r in results:
                if r.get('extraction_success'):
                    languages[r.get('detected_language', 'unknown')] += 1
            
            print(f"\nProcessed {len(results)} files, {successful} successful")
            print("Language distribution:")
            for lang, count in languages.items():
                print(f"  {lang}: {count} files")

if __name__ == "__main__":
    main()