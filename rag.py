import os
from dotenv import load_dotenv
import numpy
from openai import OpenAI
import json

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")

# Get embedding for a given text
def get_embedding(text):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=[text]
    )
    return response.data[0].embedding

#get the cosine similarity between two vectors
def cosine_similarity(A, B):
    dot_product = numpy.dot(A, B)
    norm_A = numpy.linalg.norm(A)
    norm_B = numpy.linalg.norm(B)
    return dot_product / (norm_A * norm_B)


#load the knowledge base files and create embeddings for each file
def load_documents(folder=KB_FOLDER):
    
    documents = []
    
    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue
        
        path = os.path.join(folder, filename)
        with open(path, "r", encoding="utf-8") as f:
            documents.append(
                {
                    "source": filename,
                    "text": f.read(),
                }
            )
                
    return documents


# Add embeddings to the documents
def add_embeddings(chunks):
    for chunk in chunks:
        vector = get_embedding(chunk["text"])
        chunk["vector"] = vector
        
    return chunks

#search method to search for the top_k documents for user query
def search(query, chunks, top_k=3):
    query_vector = get_embedding(query)
    
    results = []
    for chunk in chunks:
        score = cosine_similarity(query_vector, chunk["vector"])
        results.append({
            "score": float(score),
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "size": len(chunk["text"])
        })
        
    results.sort(key=lambda rec: rec["score"], reverse=True)
    return results[:top_k]

# Test the search functionality
def test(user_query, chunks, top_k=3):
    print(f"\nUser query: {user_query}\n")
    results = search(user_query, chunks, top_k)
    
    for r in results:
        print(f" {r['source']} (score: {r['score']:.4f}, size: {r['size']})")
        print(f"  {r['text']}\n")

#Takes one file and craete multiple chunk from it. one section = one chunk
def chunk_document(document):
    chunks = []
    chunk_id = 0
    
    for part in document["text"].split("\n\n"):
        if part.strip():  # Skip empty parts
            chunks.append({
                "source": document["source"],
                "chunk_id": chunk_id,
                "text": part.strip(),
            })
            chunk_id += 1

    return chunks

def create_chunks():
    documents = load_documents()
    chunks = []
    
    for document in documents:
        chunks.extend(chunk_document(document))
        
    return chunks

def save_vector_store(chunks):
    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)
        
def load_vector_store():
    with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)
    
def load_chunks():
    if os.path.exists(VECTOR_STORE_FILE):
        chunks = load_vector_store()
        print(f"Loaded {len(chunks)} chunks from the '{VECTOR_STORE_FILE}'.")
        return chunks
    else:
        chunks = create_chunks()
        chunks = add_embeddings(chunks)
        save_vector_store(chunks)
        print(f"Created and saved {len(chunks)} chunks to the vector store  '{VECTOR_STORE_FILE}'.")
    return chunks
    
chunks =load_chunks()

#search method to search for the top_k documents for user query
def search(query, top_k=3):
    query_vector = get_embedding(query)

    results = []
    for chunk in chunks:
        score = cosine_similarity(query_vector, chunk["vector"])
        results.append({
            "score": float(score),
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "size": len(chunk["text"])
        })

    results.sort(key=lambda rec: rec["score"], reverse=True)
    return results[:top_k]