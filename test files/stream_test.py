import os
from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

stream = client.chat.completions.create(
    model=os.getenv("MODEL"),
    messages=[{"role": "user", "content": "What is the capital of France?"}],
    stream=True,
    tools = TOOLS
)

full_response = ""

for chunk in stream:
    if not chunk.choices: # some chunks may not contain choices, so we skip them
        continue
    
    piece = chunk.choices[0].delta.content
    if piece:
        print(piece, end="", flush=True) #streaming the response in real-time
        full_response += piece
        
print("\n\nFull response:", full_response)