from types import SimpleNamespace

from openai import OpenAI
from dotenv import load_dotenv
import os
from tools import TOOLS, run_tool
from Utilities.utilities import log

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

messages = []

MAX_STEPS = 5
messages.append(
    {
        "role": "system",
        "content": (
                    "You are a helpful, humble assistant"
                    "Answer general questions (programming, science, advice) from your own knowledge."
                    "Use a tool ONLY when the user asks for the current time, the weather, or their city."
                    "Keep answers under 100 words"
                ),
    }
)

def stream_chat(history):
    stream = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=history,
        stream=True,
        tools = TOOLS
    )
    
    full_response = ""
    calls = {} # index -> tool call object
    label_printed = False
    
    
    # streaming starts here
    try:
        for chunk in stream:
            if not chunk.choices: # some chunks may not contain choices, so we skip them
                continue
            
            delta = chunk.choices[0].delta
            
            # 1. content streaming:  Do we have message content from LLM?
            if delta.content:
                if not label_printed:
                    print("🤖Assistant: ", end="", flush=True)
                    label_printed = True
                print(delta.content, end="", flush=True)
                full_response += delta.content
                
            # 2. tool call streaming: Do we have tool calls from LLM?
            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(id=None, function=SimpleNamespace(name="", arguments="")),
                )
                if tc.id:
                    obj.id = tc.id
                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name
                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments
    except KeyboardInterrupt:
        print("\nStreaming interrupted by user.")
        calls = {}  # Reset calls if interrupted
                
    if label_printed:
        print() # newline after the assistant's response
        
    calls_list=[]
    for key in sorted(calls):
        calls_list.append(calls[key])
        
    return full_response, calls_list

def build_tool_calls_payload(tool_calls):
    """
    converts our colleected tool calls into the dict format that the API expects for tool calls in the messages payload
    """
    payload = []
    for tool_call in tool_calls:
        tool_call_dict = {
            "id": tool_call.id,
            "function": {
                "name": tool_call.function.name,
                "arguments": tool_call.function.arguments,
            },
        }
        payload.append(tool_call_dict)
    return payload



while True:
    user_input = input("\n 👦🏻Alok: ")

    if user_input.lower() in ["exit", "quit", "bye"]:
        break

    messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )


    for step in range (MAX_STEPS):
        full_response, tool_calls = stream_chat(messages)
        
        #msg = response.choices[0].message

        if not tool_calls:
            break

        log(f"Step {step + 1}: model requested {len(tool_calls)} tool calls")

        messages.append({
            "role" : "assistant",
            "content" : full_response,
            "tool_calls" : build_tool_calls_payload(tool_calls)
        })

        for tool_call in tool_calls:
           result = run_tool(tool_call)
           messages.append({   
               "role": "tool",
               "tool_id" : tool_call.id,
               "content" : str(result),
            })

    else:
        # Ran out of the steps the model never gave the answer
        fallback = "Sorry, I could not finish this within the steps limit"
        messages.append({
            "role" : "assistant",
            "content" : fallback
        })
        print("Assistant " + fallback)
        continue
