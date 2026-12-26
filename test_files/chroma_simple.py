import os
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("EMBED_MODEL")

#get embedding for a given text
def get_embedding(text):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=[text]
    )
    return response.data[0].embedding

chunks = {
    "c0": "Travel Expense - Accommodation\nHotels are capped at 6,000 rupees per night in metro cities and 4,000 rupees elsewhere. The international limit is 150 US dollars per night.",
    "c1": "Leave Policy - Maternity Leave\nMaternity leave is 26 weeks of paid leave for the first two children. It can start up to 8 weeks before the expected delivery date.",
    "c2": "Medical Policy - Maternity Cover\nHospitalization for childbirth is covered up to 75,000 rupees. The maternity cover starts after 9 months of service.",
    "c3": "Tech Docs - Deployment\nMerges to main deploy automatically to staging. Production releases happen every Tuesday and Thursday at 2 PM IST after manager approval. Hotfixes can go out anytime with on-call lead approval.",
}

ids = list(chunks.keys())
documents = list(chunks.values())

embeddings = []
for s in documents:
    embedding = get_embedding(s)
    embeddings.append(embedding)

chroma = chromadb.PersistentClient(path="./chromadbStorage")

ACM_collection = chroma.get_or_create_collection(
    name="ACM_collection",
    configuration={
        "hnsw": {
            "space": "cosine",
        }
    }
)

ACM_collection.upsert( # it will update the existing collection if it already exists
    ids=ids,
    documents=documents,
    embeddings=embeddings,
)

query = "what is the production deployment process?"
query_embedding = get_embedding(query)


results = ACM_collection.query(
    query_embeddings=[query_embedding],
    n_results=1,
)

print(results["documents"][0])