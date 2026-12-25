import os
from dotenv import load_dotenv
import numpy
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")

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
def add_embeddings(documents):
    for document in documents:
        vector = get_embedding(document["text"])
        document["embedding"] = vector
        
    return documents

#search method to search for the top_k documents for user query
def search(query, documents, top_k=3):
    query_vector = get_embedding(query)
    
    results = []
    for document in documents:
        score = cosine_similarity(query_vector, document["embedding"])
        results.append({
            "score": float(score),
            "source": document["source"],
            "text": document["text"],
            "size": len(document["text"])
        })
        
    results.sort(key=lambda rec: rec["score"], reverse=True)
    return results[:top_k]

# Test the search functionality
def test(user_query, documents, top_k=3):
    print(f"\nUser query: {user_query}\n")
    results = search(user_query, documents, top_k)
    
    for r in results:
        print(f" {r['source']} (score: {r['score']:.4f}, size: {r['size']})")
        

# lets start testing
documents = load_documents()
documents = add_embeddings(documents)

print(f"we have loaded {len(documents)} documents from the knowledge base folder '{KB_FOLDER}' and created embeddings for each document.")
user_query = "how many days I will get for maternity leave?"
test(user_query, documents,3)