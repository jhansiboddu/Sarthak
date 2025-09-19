import os
from fastapi import FastAPI, UploadFile, File
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import whisper

# Load models once
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
os.environ["PATH"] += os.pathsep + r"C:\Users\jhans\ffmpeg-7.1.1-full_build\bin"
asr_model = whisper.load_model("base")   # or "small" if you want faster CPU

app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/")
def home():
    return {"message": "PDF/Audio Embedding API is running!"}


# 1) PDF Upload → Extract text → Embeddings
@app.post("/embed_pdf")
async def embed_pdf(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    
    # Save file
    with open(file_path, "wb") as f:
        f.write(await file.read())
    
    # Extract text
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    
    if not text.strip():
        return {"error": "No text found in PDF"}
    
    # Embedding
    embedding = embed_model.encode(text).tolist()
    
    return {
        "filename": file.filename,
        "text_sample": text[:300],  # preview first 300 chars
        "embedding_dim": len(embedding)
    }


# 2) Audio Upload → Transcribe → Embeddings
@app.post("/embed_audio")
async def embed_audio(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    
    # Save file
    with open(file_path, "wb") as f:
        f.write(await file.read())
    
    # Transcribe with Whisper
    result = asr_model.transcribe(file_path)
    text = result.get("text", "").strip()
    
    if not text:
        return {"error": "No speech detected"}
    
    # Embedding
    embedding = embed_model.encode(text).tolist()
    
    return {
        "filename": file.filename,
        "transcribed_text": text,
        "embedding_dim": len(embedding)
    }
