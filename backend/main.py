from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import os
import json
import re
import pdfplumber
import shutil
from pathlib import Path
from typing import Optional
from groq import Groq

# ── App Setup ──────────────────────────────────────────────────────────────────
app = FastAPI(title="AI Campus Policy Navigator", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config ─────────────────────────────────────────────────────────────────────
GROQ_API_KEY = "YOUR_GROQ_API_KEY_HERE"   # ← paste your Groq key here
UPLOAD_DIR = Path("uploaded_policies")
UPLOAD_DIR.mkdir(exist_ok=True)

client = Groq(api_key=GROQ_API_KEY)

# ── In-memory policy store ─────────────────────────────────────────────────────
policy_store: dict[str, list[dict]] = {}


# ── Schemas ────────────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str
    top_k: Optional[int] = 3


# ── Helpers ────────────────────────────────────────────────────────────────────
def extract_pdf_chunks(filepath: str, filename: str) -> list[dict]:
    chunks = []
    with pdfplumber.open(filepath) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                chunks.append({
                    "source": filename,
                    "page": i,
                    "text": text.strip()
                })
    return chunks


def simple_keyword_search(query: str, top_k: int = 3) -> list[dict]:
    query_words = set(re.sub(r"[^\w\s]", "", query.lower()).split())
    scored = []
    for filename, chunks in policy_store.items():
        for chunk in chunks:
            chunk_text_lower = chunk["text"].lower()
            score = sum(1 for w in query_words if w in chunk_text_lower)
            if score > 0:
                scored.append({"score": score, **chunk})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def build_prompt(question: str, context_chunks: list[dict]) -> str:
    context_text = ""
    for chunk in context_chunks:
        context_text += (
            f"\n--- Source: {chunk['source']} | Page {chunk['page']} ---\n"
            f"{chunk['text']}\n"
        )

    return f"""You are an AI Campus Policy Navigator. Answer student questions STRICTLY based on the policy documents below.

RULES:
- Only use information from the provided context.
- If answer not found, say "This information is not found in the uploaded policy documents."
- Always cite the source document and page number.
- Respond ONLY with valid JSON, no extra text.

STUDENT QUESTION: {question}

POLICY CONTEXT:
{context_text}

Respond with this exact JSON format:
{{
  "answer": "your answer here",
  "source": "filename.pdf",
  "page": 1,
  "confidence": "high"
}}"""


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "AI Campus Policy Navigator is running!", "status": "ok"}


@app.get("/policies")
def list_policies():
    return {
        "policies": [
            {"filename": name, "pages": len(chunks)}
            for name, chunks in policy_store.items()
        ],
        "total_documents": len(policy_store)
    }


@app.post("/upload")
async def upload_policy(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    save_path = UPLOAD_DIR / file.filename
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    chunks = extract_pdf_chunks(str(save_path), file.filename)

    if not chunks:
        raise HTTPException(status_code=422, detail="Could not extract text from this PDF.")

    policy_store[file.filename] = chunks

    return {
        "message": f"Successfully uploaded '{file.filename}'",
        "pages_extracted": len(chunks),
        "filename": file.filename
    }


@app.delete("/policies/{filename}")
def delete_policy(filename: str):
    if filename not in policy_store:
        raise HTTPException(status_code=404, detail="Policy not found.")
    del policy_store[filename]
    return {"message": f"'{filename}' removed successfully."}


@app.post("/ask")
async def ask_question(req: QuestionRequest):
    if not policy_store:
        raise HTTPException(
            status_code=400,
            detail="No policy documents uploaded yet. Please upload at least one PDF first."
        )

    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Step 1 – Retrieve relevant chunks
    relevant_chunks = simple_keyword_search(req.question, top_k=req.top_k)

    if not relevant_chunks:
        return JSONResponse({
            "answer": "No relevant policy sections found for your question.",
            "source": None,
            "page": None,
            "confidence": "low"
        })

    # Step 2 – Call Groq API
    prompt = build_prompt(req.question, relevant_chunks)

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=500
        )

        raw_text = response.choices[0].message.content.strip()
        raw_text = re.sub(r"^```json\s*", "", raw_text)
        raw_text = re.sub(r"\s*```$", "", raw_text)

        result = json.loads(raw_text)

    except json.JSONDecodeError:
        result = {
            "answer": response.choices[0].message.content.strip(),
            "source": relevant_chunks[0]["source"],
            "page": relevant_chunks[0]["page"],
            "confidence": "medium"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI model error: {str(e)}")

    # Step 3 – Add related sections
    result["related_sections"] = [
        {"source": c["source"], "page": c["page"], "preview": c["text"][:150] + "..."}
        for c in relevant_chunks[1:]
    ]

    return result


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "documents_loaded": len(policy_store),
        "total_chunks": sum(len(v) for v in policy_store.values())
    }