from datetime import datetime
from Utilities.utilities import log
import requests
import json

from rag import search

def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city): 
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.text

def get_user_city():
    return "Darbhanga"

def search_knowledge_base(query):
    results = search(query, top_k=2)
    
    log(f"knowledge base search {query}")
    for r in results:
        log(f"   ↪{r['score']:.2f} - {r['source']} #{r['chunk_id']}")
        
    blocks = []
    for r in results:
        sourceFileName = r["source"]
        chunk_id = r["chunk_id"]
        chunk_text = r["text"]
        
        header = f"[{sourceFileName} #{chunk_id}]"
        block = f"{header}\n{chunk_text}"
        blocks.append(block)
        
    return "\n\n".join(blocks)


TOOLS = [
    {
        "type" : "function",
        "function" : {
            "name" : "get_current_time",
            "description" : "Returns the current date and time as a formatted string.",
            "parameters" : {"type" : "object","properties" : {},}
        },
    },
    {
        "type" : "function",
         "function" : {
                "name" : "get_city_weather",
                "description" : "Returns the current weather for given city.",
                "parameters" : {
                    "type" : "object",
                    "properties" : {
                        "city" : {
                            "type" : "string",
                            "description" : "City to get the weather for.",
                    }
                }
            },
        },
    },
    {
        "type" : "function",
        "function" : {
            "name" : "get_user_city",
            "description" : "Returns the city where user lives. Use this when the user says 'my city', 'where i live' or 'my location' without naming the city.",
            "parameters" : {"type" : "object","properties" : {},}
        },
    },
    {
        "type" : "function",
        "function" : {
            "name" : "search_knowledge_base",
            "description" : "Searches the ACM corp company knowledge base : leave policies, maternity leave, paternity leave, sick leave, vacation leave, and other HR related policies. Use this when the user asks for company policies or HR related questions."
                            "reports and travel expenses policies. Use it for any question about company policies ot documentation. Use this when the user asks for company policies or HR related questions."
                            "returns the most relevant passage with thier source.",
                            
            "parameters" : {
                "type" : "object",
                "properties" : {
                    "query" : {
                        "type" : "string",
                        "description" : "The user's query to search in the knowledge base.",
                    }
                },
                "required": ["query"]
            }
        },
    }
    
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time" : get_current_time,
    "get_city_weather" : get_city_weather,
    "get_user_city" : get_user_city,
    "search_knowledge_base" : search_knowledge_base
}

def run_tool(tool_call):
    func_name = tool_call.function.name
    func_args = {}
    
    try:
        func_args = json.loads(tool_call.function.arguments or "{}")
        log(f" {func_name}({func_args})")
        fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
        result = fn(**func_args)
    except Exception as e:
        result = f"Error while running{(func_name)} : {e}"
    
    log(f"   ↪{result}")
    return str(result)