try:
    from langchain_openai import OpenAIEmbeddings
except Exception:
    OpenAIEmbeddings = None
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
import os
import json
import shutil
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
if api_key:
    os.environ["OPENAI_API_KEY"] = api_key

EMBEDDING_META_FILE = "embedding_config.json"


def _get_preferred_embedding_config():
    """Always prefer local embeddings for this project runtime."""
    return {
        "provider": "huggingface",
        "model": "all-MiniLM-L6-v2",
        "dimension": 384,
    }


def _get_local_embedding_config():
    return {
        "provider": "huggingface",
        "model": "all-MiniLM-L6-v2",
        "dimension": 384,
    }


def _get_embeddings_from_config(config):
    if config["provider"] == "openai":
        if OpenAIEmbeddings is None:
            raise RuntimeError("langchain_openai is not installed")
        return OpenAIEmbeddings(model=config["model"])
    return HuggingFaceEmbeddings(model_name=config["model"])


def _resolve_embedding_config():
    """Choose a backend that is actually usable in the current environment."""
    preferred = _get_preferred_embedding_config()
    if preferred["provider"] != "openai":
        return preferred

    if OpenAIEmbeddings is None:
        print("langchain_openai not installed, using local embeddings instead")
        return _get_local_embedding_config()

    try:
        # Force a tiny real request so connection/auth issues are caught at startup,
        # not later during the first user query.
        OpenAIEmbeddings(model=preferred["model"]).embed_query("healthcheck")
        return preferred
    except Exception as e:
        print(f"OpenAI embeddings unavailable, using local embeddings instead: {e}")
        return _get_local_embedding_config()


def _read_embedding_meta(persist_directory):
    meta_path = os.path.join(persist_directory, EMBEDDING_META_FILE)
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_embedding_meta(persist_directory, config):
    os.makedirs(persist_directory, exist_ok=True)
    meta_path = os.path.join(persist_directory, EMBEDDING_META_FILE)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def _clear_persisted_db(persist_directory):
    if os.path.exists(persist_directory):
        shutil.rmtree(persist_directory)

def get_embeddings():
    """Get embeddings with fallback to free local model if OpenAI fails"""
    try:
        config = _resolve_embedding_config()
        if config["provider"] == "openai":
            print("Attempting to use OpenAI embeddings...")
            return _get_embeddings_from_config(config)
        else:
            print("No valid OpenAI API key, using free local embeddings...")
            return _get_embeddings_from_config(config)
    except Exception as e:
        print(f"OpenAI connection failed: {e}")
        print("Falling back to free local embeddings...")
        return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def save_to_vector_db(scraped_data):
    persist_directory = os.path.join(os.path.dirname(__file__), 'chroma_db')
    expected_config = _resolve_embedding_config()
    
    # Check if persisted database exists
    if os.path.exists(persist_directory):
        print("Loading existing vector database...")
        stored_config = _read_embedding_meta(persist_directory)

        # If the stored embedding backend differs from the active one, rebuild.
        # This avoids runtime errors like: expected dimension 384, got 1536.
        if stored_config != expected_config:
            print(f"Embedding config changed or missing. Stored={stored_config}, Active={expected_config}")
            print("Deleting old database and creating new one...")
            _clear_persisted_db(persist_directory)

    # Check again after possible cleanup
    if os.path.exists(persist_directory):
        embeddings = _get_embeddings_from_config(expected_config)
        try:
            vectordb = Chroma(
                persist_directory=persist_directory,
                embedding_function=embeddings,
                collection_name="college_data"
            )
            return vectordb
        except Exception as e:
            print(f"Error loading existing vectordb (likely dimension mismatch): {e}")
            print("Deleting old database and creating new one...")
            _clear_persisted_db(persist_directory)
    
    print("Creating new vector database...")
    
    # Split long texts into better chunks for retrieval
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # Larger chunks for more context
        chunk_overlap=200,  # Overlap to maintain continuity
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    texts = []
    metadatas = []
    
    for item in scraped_data:
        # Split text if it's too long
        text = item.get("text") or item.get("content") or ""
        if not text:
            continue
        if len(text) > 1000:
            chunks = text_splitter.split_text(text)
            for chunk in chunks:
                texts.append(chunk)
                metadatas.append({"url": item["url"]})
        else:
            texts.append(text)
            metadatas.append({"url": item["url"]})

    # Try with error handling for connection issues
    embeddings = None
    vectordb = None
    
    try:
        # First attempt with OpenAI if available
        if expected_config["provider"] == "openai" and OpenAIEmbeddings is not None:
            print("Attempting to create embeddings with OpenAI...")
            embeddings = OpenAIEmbeddings(model=expected_config["model"])
            vectordb = Chroma.from_texts(
                texts=texts,
                embedding=embeddings,
                metadatas=metadatas,
                collection_name="college_data",
                persist_directory=persist_directory
            )
            _write_embedding_meta(persist_directory, expected_config)
            print("Successfully created vector database with OpenAI embeddings")
            return vectordb
    except Exception as e:
        print(f"OpenAI embeddings failed: {e}")
        print("Falling back to local HuggingFace embeddings...")
    
    # Fallback to local embeddings
    try:
        print("Creating embeddings with local HuggingFace model...")
        fallback_config = _get_local_embedding_config()
        embeddings = HuggingFaceEmbeddings(model_name=fallback_config["model"])
        vectordb = Chroma.from_texts(
            texts=texts,
            embedding=embeddings,
            metadatas=metadatas,
            collection_name="college_data",
            persist_directory=persist_directory
        )
        _write_embedding_meta(persist_directory, fallback_config)
        print("Successfully created vector database with local embeddings")
        return vectordb
    except Exception as e:
        print(f"Local embeddings also failed: {e}")
        raise Exception("Failed to create vector database with local embeddings")

# vectordb = save_to_vector_db(data)
# print(vectordb)
