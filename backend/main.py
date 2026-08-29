import logging
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import requests
from dotenv import load_dotenv
from supabase import create_client, Client
from groq import Groq

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=GROQ_API_KEY)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("app.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = FastAPI()

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Please try again later."}
    )

# Frontend ko connect karne ke liye CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    query: str

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    user_query = request.query
    
    try:
        # 1. User ke sawal ko vector mein convert karna
        embedding_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={GEMINI_API_KEY}"
        payload = {
            "model": "models/gemini-embedding-001",
            "content": {"parts": [{"text": user_query}]}
        }
        embed_res = requests.post(embedding_url, json=payload).json()
        
        if 'embedding' not in embed_res:
            raise Exception("Embedding failed.")
            
        query_vector = embed_res['embedding']['values']

        # 2. Supabase mein Similar text dhoondna (Threshold 0.3 rakha hai taake relevant data mile)
        search_res = supabase.rpc(
            'match_fiqh_pages',
            {'query_embedding': query_vector, 'match_threshold': 0.3, 'match_count': 1}
        ).execute()

        if not search_res.data:
            return {"reply": "Maazrat, is masle ka hawala filhal meri database (Namaz kay Ahkam) mein nahi mila."}

        # 3. Database se mila hua text aur page number
        best_match = search_res.data[0]
        context_text = best_match['content']
        page_num = best_match['page_number']

        # 4. Groq se strict jawab banwana
        system_prompt = f"""
        Tum DawateIslami ke AI chatbot ho. 
        Niche diye gaye 'Fiqh Context' ko parh kar user ke sawal ka jawab do.
        IMPORTANT: Hamesha khalis Urdu zaban (Urdu script/Nastaliq) mein jawab do. Sawal kisi bhi zaban (English, Roman Urdu, etc.) mein poocha jaye, tumhara jawab sirf aur sirf Urdu (اردو) script mein hona chahiye. Roman Urdu istemal NAHI karni.
        Shariat ka masla hai isliye ghalti ki gunjaish nahi hai. 
        Agar jawab sirf diye gaye context mein mojood nahi hai, to apni taraf se kuch mat likhna aur Urdu mein keh dena 'Mujhe iska theek ilm nahi'.
        Jawab ke aakhir mein 'Reference: Namaz kay Ahkam, Page {page_num}' zaroor likhna.
        
        Fiqh Context:
        {context_text}
        """
        
        response = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"User Query: {user_query}"}
            ],
            model="qwen/qwen3.8-27b"
        )

        return {"reply": response.choices[0].message.content}

    except Exception as e:
        logger.error(f"Error in chat_endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))