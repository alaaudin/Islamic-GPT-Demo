import json
import os
import time
import requests
from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not all([GEMINI_API_KEY, SUPABASE_URL, SUPABASE_KEY]):
    print("Error: .env file mein sab keys set nahi hain!")
    exit()

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

print("Step 1: Google se available embedding model auto-detect kar rahe hain...")
models_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
models_response = requests.get(models_url).json()

embedding_model = None
if 'models' in models_response:
    for m in models_response['models']:
        # Aisa model dhundhna jo embedContent support kare
        if 'embedContent' in m.get('supportedGenerationMethods', []):
            embedding_model = m['name'] 
            break

if not embedding_model:
    print("Error: Tumhari API key par koi bhi embedding model allowed nahi hai.")
    exit()

print(f"Success: Auto-detected Model -> {embedding_model}")

with open("extracted_pages.json", "r", encoding="utf-8") as file:
    pages_data = json.load(file)

print(f"Step 2: Total {len(pages_data)} pages upload ke liye ready hain...")

# Dynamic API URL
API_URL = f"https://generativelanguage.googleapis.com/v1beta/{embedding_model}:embedContent?key={GEMINI_API_KEY}"
HEADERS = {'Content-Type': 'application/json'}

for page in pages_data:
    try:
        print(f"Page {page['page_number']} ke vectors generate ho rahe hain...")
        
        payload = {
            "model": embedding_model,
            "content": {
                "parts": [{"text": page['content']}]
            }
        }
        
        response = requests.post(API_URL, headers=HEADERS, json=payload)
        response_data = response.json()
        
        if 'embedding' in response_data:
            embedding = response_data['embedding']['values']
            
            # Supabase mein insert karna
            supabase.table("fiqh_pages").insert({
                "page_number": page['page_number'],
                "content": page['content'],
                "embedding": embedding
            }).execute()
            
            print(f"Page {page['page_number']} successfully Supabase mein save ho gaya!")
        else:
            print(f"API Error at page {page['page_number']}: {response_data}")
            
        time.sleep(2) # Rate limit protection
        
    except Exception as e:
        print(f"Error at page {page['page_number']}: {e}")

print("Data upload process complete!")