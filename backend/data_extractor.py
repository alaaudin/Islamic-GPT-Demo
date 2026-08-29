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
    print(f"\n--- PDF Extraction Started (Smart Resume) ---")
    
    doc = fitz.open(pdf_path)
    total_pdf_pages = len(doc)
    
    # Pehle se mojood data load karna taake wahan se aage shuru ho
    extracted_data = []
    start_page_index = 0
    
    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            try:
                extracted_data = json.load(f)
                start_page_index = len(extracted_data) 
                print(f"Database mein {start_page_index} pages pehle se hain. Page {start_page_index + 1} se start kar rahe hain...")
            except json.JSONDecodeError:
                print("JSON file khali ya corrupt hai, zero se start kar rahe hain.")
    
    # Agle 50 pages ka target (tum chaho toh isay barha sakte ho)
    pages_to_process_now = 50
    end_page_index = min(start_page_index + pages_to_process_now, total_pdf_pages)
    
    if start_page_index >= total_pdf_pages:
        print("Poori kitab already extract ho chuki hai!")
        return

    for page_num in range(start_page_index, end_page_index):
        print(f"[{page_num + 1}/{total_pdf_pages}] Extracting text...", end=" ", flush=True)
        
        page = doc.load_page(page_num)
        pix = page.get_pixmap(dpi=150) 
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data))
        
        prompt = "This image contains text in Urdu (Nastaliq script) and Arabic. Extract all text exactly as written. Preserve right-to-left reading order. Do not translate. Return ONLY the extracted text."
        
        success = False
        retries = 0
        max_retries = 4 
        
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
            print(f"\n   -> Page {page_num + 1} skipped.")
                
    print(f"\nSuccess! Batch complete. Data '{OUTPUT_JSON}' mein mehfooz hai.")

if __name__ == "__main__":
    extract_scanned_pdf_with_gemini(PDF_FILE)