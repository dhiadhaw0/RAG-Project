from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
from pathlib import Path
import logging
import os

load_dotenv()


logger = logging.getLogger("rag_pipeline")

EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384

_model = SentenceTransformer(EMBED_MODEL)
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


def load_and_chunk_pdf(path: str) -> list[str]:
    docs = PDFReader().load_data(file=Path(path))
    texts = [d.text for d in docs if getattr(d, "text", None)]
    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))
    return chunks


def embed_texts(texts: list[str], batch: int = 16) -> list[list[float]]:
    return _model.encode(texts, batch_size=batch).tolist()


LLM_MODEL = "meta-llama/Llama-3.1-8B-Instruct"

_llm_client = InferenceClient(model=LLM_MODEL, token=os.getenv("HF_API_KEY"))


def generate_answer(question: str, contexts: list[str]) -> str:
    context_block = "\n\n---\n\n".join(contexts)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant. Answer the user's question using ONLY "
                "the provided context. If the context does not contain enough information, "
                "say so honestly. Be concise and accurate."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context_block}\n\nQuestion: {question}",
        },
    ]
    response = _llm_client.chat_completion(messages=messages, max_tokens=512)
    return response.choices[0].message.content
