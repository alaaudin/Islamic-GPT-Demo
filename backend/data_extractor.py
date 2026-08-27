import pymupdf as fitz
from google import genai
from PIL import Image
import io
import os
import time
import json
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("Error: .env file mein GEMINI_API_KEY set nahi hai!")
    exit()

client = genai.Client(api_key=GEMINI_API_KEY)
PDF_FILE = "namaz-kay-ahkam.pdf"
OUTPUT_JSON = "extracted_pages.json" # Nayi JSON file

def extract_scanned_pdf_with_gemini(pdf_path):
    print(f"Reading Scanned PDF: {pdf_path}...")
    
    try:
        doc = fitz.open(pdf_path)
        extracted_data = []
        
        # Test ke liye abhi 3 pages
        total_pages_to_extract = min(3, len(doc)) 
        
        for page_num in range(total_pages_to_extract):
            print(f"Extracting text from page {page_num + 1}...")
            
            # DPI 300 kar diya taake Nastaliq script clear ho
            page = doc.load_page(page_num)
            pix = page.get_pixmap(dpi=300) 
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # Prompt ko mazeed strict aur clear kar diya hai
            prompt = "This image contains text in Urdu (Nastaliq script) and Arabic. Carefully extract all the text exactly as written. Preserve the correct right-to-left reading order, spaces, and formatting. Do not translate. Only return the exact extracted text."
            
            response = client.models.generate_content(
                model='gemini-3.6-flash',
                contents=[prompt, img]
            )
            
            if response.text:
                extracted_data.append({
                    "page_number": page_num + 1,
                    "content": response.text.strip()
                })
            
            time.sleep(4) 
            
        # Data ko successfully JSON file mein save karna
        with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
            json.dump(extracted_data, f, ensure_ascii=False, indent=4)
            
        print(f"\nSuccess! Text perfectly extract ho kar '{OUTPUT_JSON}' mein save ho gaya hai.")
        return extracted_data
        
    except Exception as e:
        print(f"Error: {e}")
        return []

if __name__ == "__main__":
    pdf_pages_data = extract_scanned_pdf_with_gemini(PDF_FILE)
    
    if pdf_pages_data and len(pdf_pages_data) > 1:
        print("\n--- PAGE 2 PREVIEW ---")
        print(pdf_pages_data[1]["content"][:500])
        print("----------------------\n")