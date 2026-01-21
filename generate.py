import os
import torch
import numpy as np
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForCausalLM


# ==============================
# 1. НАСТРОЙКИ
# ==============================

PDF_PATH = r"gorodok.pdf"

EMBEDDING_MODEL_PATH = r"models/paraphrase-MiniLM-L6-v2"
LLM_MODEL_PATH = r"models/Qwen2.5-7B-Instruct"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 120
TOP_K = 5


# ==============================
# 2. ИЗВЛЕЧЕНИЕ ТЕКСТА ИЗ PDF
# ==============================

def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text


if not os.path.exists(PDF_PATH):
    raise FileNotFoundError("PDF файл не найден")

raw_text = extract_text_from_pdf(PDF_PATH)
print(f"[INFO] Извлечено {len(raw_text)} символов текста")


# ==============================
# 3. ЧАНКИНГ
# ==============================

def chunk_text(text: str, size: int, overlap: int):
    chunks = []
    step = size - overlap
    for i in range(0, len(text), step):
        chunk = text[i:i + size]
        if len(chunk.strip()) > 50:
            chunks.append(chunk)
    return chunks


text_chunks = chunk_text(raw_text, CHUNK_SIZE, CHUNK_OVERLAP)
print(f"[INFO] Создано {len(text_chunks)} текстовых фрагментов")


# ==============================
# 4. ЭМБЕДДИНГИ
# ==============================

embedder = SentenceTransformer(EMBEDDING_MODEL_PATH, device="cuda")

embeddings = embedder.encode(
    text_chunks,
    convert_to_numpy=True,
    show_progress_bar=True,
    normalize_embeddings=True
)

print(f"[INFO] Размерность эмбеддингов: {embeddings.shape}")


# ==============================
# 5. ПОИСК РЕЛЕВАНТНОГО КОНТЕКСТА
# ==============================

def retrieve_context(query: str, k: int):
    query_embedding = embedder.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    similarities = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = np.argsort(similarities)[::-1][:k]

    return [text_chunks[i] for i in top_indices]


# ==============================
# 6. ЗАГРУЗКА QWEN2.5-7B (CUDA, 4bit)
# ==============================

tokenizer = AutoTokenizer.from_pretrained(
    LLM_MODEL_PATH,
    use_fast=True,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    LLM_MODEL_PATH,
    device_map="auto",
    torch_dtype=torch.float16,
    load_in_4bit=True,
    trust_remote_code=True
)

model.eval()


# ==============================
# 7. RAG PROMPT
# ==============================

def build_rag_prompt(context_chunks, question):
    context = "\n\n".join(context_chunks)

    return f"""
Ты читаешь текст и отвечаешь только по нему. Отвечай только на те вопросы, которые я тебе задаю, не додумывая свои и прочее.  

Правила:  
1. Отвечай только одним коротким предложением или списком, без объяснений, рассуждений и интерпретаций.  
2. Если информация в тексте не указана, пиши строго: «В тексте не указано».  
3. Используй точные имена, термины и факты, как в тексте.  
4. Ни слова больше нужного — никаких лишних деталей.  


Контекст:
{context}

Вопрос:
{question}

Ответ:
""".strip()


# ==============================
# 8. ГЕНЕРАЦИЯ ОТВЕТА
# ==============================

def generate_answer(prompt, max_new_tokens=512):
    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.2,
            top_p=0.9,
            repetition_penalty=1.1
        )

    decoded = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    return decoded[len(prompt):].strip()


# ==============================
# 9. ОСНОВНОЙ ЦИКЛ
# ==============================

if __name__ == "__main__":
    while True:
        question = input("\nВведите вопрос (или 'exit'): ").strip()
        if question.lower() == "exit":
            break

        context = retrieve_context(question, TOP_K)
        prompt = build_rag_prompt(context, question)
        answer = generate_answer(prompt)

        print("\nОТВЕТ:\n")
        print(answer)
