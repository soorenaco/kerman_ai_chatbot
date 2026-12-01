"""
سامانه پیشنهادگر سرمایه‌گذاری کرمان
Kerman Investment Advisory Chatbot
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from typing import List
import json, pickle, os, time, numpy as np
from openai import OpenAI
from dotenv import load_dotenv   # ← اضافه کن

# =====================
# تنظیمات / Settings
# =====================
load_dotenv()   # بارگذاری فایل .env

AVALAI_API_KEY = os.getenv("AVALAI_API_KEY")

if not AVALAI_API_KEY:
    raise ValueError("AVALAI_API_KEY in .env file not found! لطفاً فایل .env را چک کنید.")

# api.avalapis.ir فقط از داخل ایران در دسترسه ولی پایدارتره (بدون نیاز به مسیر خارجی)
# اگه سرورت به هر دلیلی دسترسی مستقیم داخلی نداشت، می‌تونی با AVALAI_BASE_URL این مقدار رو
# به https://api.avalai.ir/v1 تغییر بدی
AVALAI_BASE_URL = os.getenv("AVALAI_BASE_URL", "https://api.avalapis.ir/v1")

INDEX_PATH = os.getenv("INDEX_PATH", "projects.index")
METADATA_PATH = os.getenv("METADATA_PATH", "projects_metadata.pkl")

# --- تنظیمات fallback مدل محلی (Ollama) ---
# اگر همه‌ی مدل‌های Groq قطع/محدود بودن، به این مدل محلی سوییچ می‌کنیم.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct-q4_K_M")
OLLAMA_ENABLED = os.getenv("OLLAMA_ENABLED", "true").lower() == "true"

app = FastAPI(title="Kerman Investment Advisor")
# =====================
# بارگذاری مدل‌ها
# =====================
print("Loading embedding model...")
from sentence_transformers import SentenceTransformer
embedder = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

print("Loading FAISS index...")
import faiss
index = faiss.read_index(INDEX_PATH)

with open(METADATA_PATH, 'rb') as f:
    meta = pickle.load(f)

projects = meta['projects']
project_texts = meta['texts']
print(f"Loaded {len(projects)} projects ✓")

# اتصال به AvalAI (پروکسی ریالی/داخلی به مدل‌های OpenAI و غیره)
client = OpenAI(
    base_url=AVALAI_BASE_URL,
    api_key=AVALAI_API_KEY,
)

# کلاینت دوم برای مدل محلی روی خود سرور (از طریق Ollama)
# api_key واقعی چک نمی‌شه، Ollama فقط رشته‌ای می‌خواد که خالی نباشه
ollama_client = OpenAI(
    base_url=OLLAMA_BASE_URL,
    api_key="ollama-local",
) if OLLAMA_ENABLED else None

# =====================
# System Prompt دوزبانه
# =====================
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


# =====================
# توابع اصلی
# =====================
def search_projects(query: str, top_k: int = 4):
    query_vec = embedder.encode(
        [query], normalize_embeddings=True
    ).astype(np.float32)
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

    # لیست مدل‌ها به ترتیب اولویت (اول قوی‌ترین) — همه روی AvalAI
    models = [
        "gpt-4o-mini",
        "gpt-4o",
    ]

    for model_name in models:
        try:
            print(f"🔄 Trying model: {model_name}")

            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                max_tokens=512,
                temperature=0.35,
                timeout=15,  # اگر AvalAI قطع/کند باشه زود fallback کن، منتظر نمون
            )
            print(f"✅ Success with model: {model_name}")
            return response.choices[0].message.content

        except Exception as e:
            print(f"❌ Model {model_name} failed: {type(e).__name__} - {str(e)[:100]}")
            continue  # برو سراغ مدل بعدی

    # --- AvalAI کلاً در دسترس نبود → fallback به مدل محلی روی خود سرور ---
    if ollama_client is not None:
        try:
            print(f"🖥️  AvalAI unavailable, falling back to local model: {OLLAMA_MODEL}")
            t0 = time.time()
            response = ollama_client.chat.completions.create(
                model=OLLAMA_MODEL,
                messages=messages,
                max_tokens=1024,
                temperature=0.35,
                timeout=90,  # مدل محلی روی CPU کندتره، تایم‌اوت بیشتر لازم داره
            )
            elapsed = time.time() - t0
            print(f"✅ Local fallback succeeded in {elapsed:.1f}s")
            reply = response.choices[0].message.content
            # علامت کوچیک که کاربر/دولوپر بدونه از مدل محلی جواب گرفته (اختیاری، می‌تونی حذفش کنی)
            return reply
        except Exception as e:
            print(f"❌ Local fallback failed too: {type(e).__name__} - {str(e)[:200]}")

    # اگر هیچ مدلی (نه Groq نه محلی) کار نکرد
    return "متأسفانه در حال حاضر سیستم با محدودیت مواجه شده. لطفاً چند دقیقه صبر کنید و دوباره امتحان کنید."
# =====================
# API Routes
# =====================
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
        print("=== ERROR DETAILS ===")
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        print("====================")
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