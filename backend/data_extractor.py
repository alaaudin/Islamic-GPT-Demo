import warnings
warnings.filterwarnings("ignore")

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
OUTPUT_JSON = "extracted_pages.json"

def extract_scanned_pdf_with_gemini(pdf_path):
    print(f"\n--- PDF Extraction Started (Gemini) ---")
    
    doc = fitz.open(pdf_path)
    extracted_data = []
    
    # User requirement ke mutabiq 23 pages ki limit
    total_pages = min(21, len(doc)) 
    
    for page_num in range(total_pages):
        print(f"[{page_num + 1}/{total_pages}] Extracting text...", end=" ", flush=True)
        
        page = doc.load_page(page_num)
        pix = page.get_pixmap(dpi=150) 
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data))
        
        prompt = "This image contains text in Urdu (Nastaliq script) and Arabic. Extract all text exactly as written. Preserve right-to-left reading order. Do not translate. Return ONLY the extracted text."
        
        success = False
        retries = 0
        max_retries = 4 # Infinite loop se bachne ke liye 4 dafa try karega
        
        while not success and retries < max_retries:
            try:
                response = client.models.generate_content(
                    model='gemini-3.6-flash',
                    contents=[prompt, img]
                )
                
                extracted_data.append({
                    "page_number": page_num + 1,
                    "content": response.text.strip()
                })
                
                # LIVE SAVE: Har page ke foran baad JSON update hoga
                with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
                    json.dump(extracted_data, f, ensure_ascii=False, indent=4)
                    
                print("Done!")
                success = True
                time.sleep(5) 
                
            except Exception as e:
                error_msg = str(e).lower()
                if "429" in error_msg or "exhausted" in error_msg or "quota" in error_msg:
                    retries += 1
                    print(f"\n   -> [API Limit] 30 seconds wait kar rahe hain... (Attempt {retries}/{max_retries})", end=" ", flush=True)
                    time.sleep(30)
                else:
                    print(f"\n   -> [Error]: {e}")
                    break
        
        if not success:
            print(f"\n   -> Page {page_num + 1} skipped due to continuous API limits.")
                
    print(f"\nSuccess! Process finished. Data '{OUTPUT_JSON}' mein mehfooz hai.")

if __name__ == "__main__":
    extract_scanned_pdf_with_gemini(PDF_FILE)