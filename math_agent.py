import os
from openai import OpenAI
from dotenv import load_dotenv

# Load API key from .env
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Define our math tool
def add(a: int, b: int) -> int:
    return a + b

def multiply(a: int, b: int) -> int:
    return a * b

# Define tools (functions) for GPT
tools = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "Add two numbers together",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "First number"},
                    "b": {"type": "integer", "description": "Second number"},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two numbers together",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "First number"},
                    "b": {"type": "integer", "description": "Second number"},
                },
                "required": ["a", "b"],
            },
        },
    },
]

def run_agent(question: str):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a math assistant. Use tools if needed."},
            {"role": "user", "content": question},
        ],
        tools=tools,
    )

    message = response.choices[0].message

    # If the model wants to call a tool
    if message.tool_calls:
        for tool_call in message.tool_calls:
            func_name = tool_call.function.name
            args = eval(tool_call.function.arguments)

            if func_name == "add":
                result = add(**args)
            elif func_name == "multiply":
                result = multiply(**args)
            else:
                result = "Unknown tool"

            # Send the result back to the model
            followup = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a math assistant. Use tools if needed."},
                    {"role": "user", "content": question},
                    message,
                    {"role": "tool", "tool_call_id": tool_call.id, "content": str(result)},
                ],
            )
            return followup.choices[0].message.content

    # If no tool needed, just return the answer
    return message.content


if __name__ == "__main__":
    questions = [
        "What is 5 + 7?",
        "Can you multiply 6 and 8?",
        "What is 12 + 15?"
    ]

    for q in questions:
        print(f"Q: {q}")
        print(f"A: {run_agent(q)}\n")
