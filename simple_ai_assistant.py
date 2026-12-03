from openai import OpenAI
from dotenv import load_dotenv
import os
from tools import Tools, FUNCTION_NAME_TO_FUNCTION_MAP
import json

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

messages = []
messages.append(
    {
        "role": "system",
        "content": "Act like very humble agent and always respond under 20 words"
    }
)

while True:
    user_input = input("\nAlok: ")

    if user_input.lower() in ["exit", "quit", "bye"]:
        break

    messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages,
        tools=Tools
    )

    msg = response.choices[0].message
    if msg.tool_calls:
        messages.append(msg)

        for tool_call in msg.tool_calls:
           func_name = tool_call.function.name
           func_args = json.loads(tool_call.function.arguments or "{}")

           fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
           result = fn(**func_args)

           messages.append({   
               "role": "tool",
               "tool_id" : tool_call.id,
               "content" : str(result),
           })

    #2nd call to llm api
    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=messages
    )

    msg = response.choices[0].message

    messages.append({
        "role" : "assistant",
        "content" : msg.content
    })

    print("Assistant: " + msg.content)