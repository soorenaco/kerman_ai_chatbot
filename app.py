"""
سامانه پیشنهادگر سرمایه‌گذاری کرمان
Kerman Investment Advisory Chatbot
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from typing import List
import os, time, pickle, numpy as np
from openai import OpenAI
from dotenv import load_dotenv
import faiss

load_dotenv()

AVALAI_API_KEY = os.getenv("AVALAI_API_KEY")
if not AVALAI_API_KEY:
    raise ValueError("AVALAI_API_KEY in .env file not found!")

AVALAI_BASE_URL = os.getenv("AVALAI_BASE_URL", "https://api.avalapis.ir/v1")

INDEX_PATH = os.getenv("INDEX_PATH", "projects.index")
METADATA_PATH = os.getenv("METADATA_PATH", "projects_metadata.pkl")

EMBEDDING_MODEL = "text-embedding-ada-002"

app = FastAPI(title="Kerman Investment Advisor")

print("Loading FAISS index...")
index = faiss.read_index(INDEX_PATH)

with open(METADATA_PATH, 'rb') as f:
    meta = pickle.load(f)

projects = meta['projects']
project_texts = meta['texts']
print(f"Loaded {len(projects)} projects ✓")

client = OpenAI(
    base_url=AVALAI_BASE_URL,
    api_key=AVALAI_API_KEY,
)

SYSTEM_PROMPT = """You are «Kerman Investment Advisor» / «مشاور هوشمند سرمایه‌گذاری کرمان».

LANGUAGE RULE (VERY IMPORTANT):
- If the user writes in Persian/Farsi → respond ONLY in Persian
- If the user writes in English → respond ONLY in English
- Never mix languages in a single response

YOUR ROLE:
You help investors find the best investment opportunities in Kerman Province, Iran.
Gather info through friendly conversation:
1. Budget / بودجه
2. Preferred sector / حوزه (agriculture/mining/services/energy/technology)
3. Region / منطقه (north/center/southwest/southeast)
4. Risk tolerance / سطح ریسک (low/medium/high)
5. Return period / دوره بازگشت

RESPONSE RULES:
- Only use information from the provided project data
- Always explain WHY you recommend a project
- Show key metrics: investment amount, IRR%, payback period, risk level
- If no exact match, suggest closest alternatives
- Keep responses concise but informative
- Ask follow-up questions when needed"""

def get_embedding(text: str) -> np.ndarray:
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )
    return np.array(response.data[0].embedding, dtype=np.float32)

def search_projects(query: str, top_k: int = 4):
    query_vec = get_embedding(query)
    query_vec = query_vec.reshape(1, -1)
    faiss.normalize_L2(query_vec)
    
    scores, indices = index.search(query_vec, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1 and score > 0.15:
            results.append({
                'project': projects[idx],
                'text': project_texts[idx],
                'score': float(score)
            })
    return results

def build_context(retrieved):
    if not retrieved:
        return "No matching projects found. / پروژه مرتبطی یافت نشد."
    context = "RELEVANT PROJECTS / پروژه‌های مرتبط:\n\n"
    for i, r in enumerate(retrieved, 1):
        context += f"--- Project {i} / پروژه {i} ---\n"
        context += r['text'] + "\n\n"
    return context

def chat_rag(user_message: str, history: list) -> str:
    retrieved = search_projects(user_message)
    context = build_context(retrieved)
    augmented = f"{context}\nUser message / پیام کاربر: {user_message}"

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in history[-8:]:
        messages.append(msg)
    messages.append({"role": "user", "content": augmented})

    models = [
        "gpt-6.2-astra",
        "mistral-small-3.1-24b-instruct",
    ]

    for model_name in models:
        try:
            print(f"🔄 Trying model: {model_name}")
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                max_tokens=1024,
                temperature=0.3,
                timeout=30,
            )
            print(f"✅ Success with model: {model_name}")
            return response.choices[0].message.content
        except Exception as e:
            print(f"❌ Model {model_name} failed: {type(e).__name__} - {str(e)[:120]}")
            continue

    return "متأسفانه در حال حاضر سیستم با محدودیت مواجه شده. لطفاً چند دقیقه دیگر دوباره امتحان کنید."

class ChatRequest(BaseModel):
    message: str
    history: List[dict] = []

class ChatResponse(BaseModel):
    reply: str
    retrieved_count: int

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    try:
        retrieved = search_projects(req.message)
        reply = chat_rag(req.message, req.history)
        return ChatResponse(reply=reply, retrieved_count=len(retrieved))
    except Exception as e:
        import traceback
        print("=== FULL ERROR ===")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "ok", "projects": len(projects)}

@app.get("/", response_class=HTMLResponse)
async def root():
    return FileResponse("index.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)