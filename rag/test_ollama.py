
import ollama

response = ollama.chat(
    model="qwen3:4b",
    messages=[
        {
            "role": "user",
            "content": "Explain an arrival surge in a banking queue in two sentences."
        }
    ]
)

print(response["message"]["content"])

