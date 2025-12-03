import chromadb
from chromadb.utils import embedding_functions
import time
from pypdf import PdfReader
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter # <-- This is the NEW, correct path

# Initialize Local Vector DB
chroma_client = chromadb.PersistentClient(path="./my_local_brain")
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

# Collections
concepts_collection = chroma_client.get_or_create_collection(name="student_concepts", embedding_function=sentence_transformer_ef)
syllabus_collection = chroma_client.get_or_create_collection(name="university_syllabus", embedding_function=sentence_transformer_ef)

def ingest_syllabus_pdf(pdf_file_path, filename_tag="syllabus"):
    """
    Reads a PDF, intelligently chunks it, and stores it in the Vector DB.
    """
    reader = PdfReader(pdf_file_path)
    full_text = ""
    
    print(f"Reading {filename_tag}...")
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
            
    # SMART CHUNKING (The Upgrade)
    # Instead of page-by-page, we split by logical paragraph structure
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = text_splitter.split_text(full_text)
    
    ids = []
    metadatas = []
    documents = []
    
    for i, chunk in enumerate(chunks):
        chunk_id = f"{filename_tag}_chunk_{i}_{int(time.time())}"
        ids.append(chunk_id)
        documents.append(chunk)
        metadatas.append({"source": filename_tag, "chunk_index": i})
        
    if documents:
        syllabus_collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
        return len(documents)
    return 0

def recall_syllabus(query):
    """
    Retrieves the most relevant 3 chunks from the Knowledge Base.
    """
    results = syllabus_collection.query(query_texts=[query], n_results=3)
    
    if results['documents'] and len(results['documents'][0]) > 0:
        # Combine the top 3 chunks into one context block
        context_str = "\n---\n".join(results['documents'][0])
        return context_str
    return "No specific syllabus reference found."

# ... (Keep remember_concept and recall_context as is) ...
def remember_concept(user_id, concept, mistake_details):
    timestamp = str(int(time.time()))
    doc_id = f"{user_id}_{timestamp}"
    concepts_collection.add(
        documents=[f"User struggled with {concept}. Mistake: {mistake_details}"],
        metadatas=[{"topic": concept, "type": "weakness", "timestamp": timestamp}],
        ids=[doc_id]
    )

def recall_context(user_id, current_query):
    results = concepts_collection.query(query_texts=[current_query], n_results=2)
    if results['documents'] and len(results['documents'][0]) > 0:
        return results['documents'][0]
    return []