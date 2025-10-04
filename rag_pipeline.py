# Updated imports
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

# Define the path for the persistent vector store
DB_FAISS_PATH = "vectorstore/"

def create_vectorstore(data_path="data/docs/"):
    """
    Build and save a FAISS vectorstore from documents.
    This function processes all documents, creates embeddings,
    and saves the resulting index to disk.

    Args:
        data_path (str): Path to the folder containing documents.

    Returns:
        FAISS vectorstore or None if no documents are found.
    """
    docs = []
    # Load all documents
    for file in os.listdir(data_path):
        full_path = os.path.join(data_path, file)
        if file.endswith(".pdf"):
            loader = PyPDFLoader(full_path)
            docs.extend(loader.load())
        elif file.endswith(".txt"):
            loader = TextLoader(full_path)
            docs.extend(loader.load())

    if not docs:
        print("No documents found to build vectorstore.")
        return None

    # Split documents into chunks
    print(f"Splitting {len(docs)} documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")

    # Generate embeddings (this is the slow part)
    print("Generating embeddings with Ollama...")
    embeddings = OllamaEmbeddings(model="mistral")

    # Create and save the FAISS vectorstore
    print("Creating and saving the vectorstore...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(DB_FAISS_PATH)
    print(f"Vectorstore saved successfully to {DB_FAISS_PATH}")

    return vectorstore
