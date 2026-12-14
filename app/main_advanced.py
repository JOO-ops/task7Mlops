import gradio as gr
import requests
import chromadb
from chromadb.utils import embedding_functions
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent.parent / "db_advanced"
client = chromadb.PersistentClient(path=str(DB_PATH))

# Must use EXACT same embedding setup as ingestion
ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = client.get_collection(name="frankenstein", embedding_function=ef)  # type: ignore


def query_advanced(question):
    # Retrieve top 3 chunks
    results = collection.query(query_texts=[question], n_results=3)
    context = "\n\n".join(results["documents"][0])  # type: ignore

    prompt = f"Using ONLY this context:\n{context}\n\nAnswer: {question}"

    # Generate using Qwen 2.5 1.5B
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": "qwen2.5:1.5b", "prompt": prompt, "stream": False},
    )
    return response.json().get("response", "Error"), context


gui = gr.Interface(
    fn=query_advanced,
    inputs="text",
    outputs=[gr.Textbox(label="Answer"), gr.Textbox(label="Context Used", lines=25)],
    title="Frankenstein RAG",
    description="Ask a question. Uses local SentenceTransformers (all-MiniLM-L6-v2) for Embeddings and Ollama (Qwen 2.5 1.5B) for Generation."
)
gui.launch(server_port=8001)


# Who is Henry Clerval?
