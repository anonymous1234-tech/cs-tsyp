import requests

# Single file extraction
url = "http://localhost:8000/extract-cv"

with open("cveng.pdf", "rb") as f:
    files = {"file": ("cveng.pdf", f, "application/pdf")}
    data = {"use_ocr": False}
    
    response = requests.post(url, files=files, data=data)
    result = response.json()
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