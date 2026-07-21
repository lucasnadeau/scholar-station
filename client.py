# python3 client.py

import requests

API_URL = "http://c3p2.cs.northwestern.edu:8000/chat"
chat_history = []

print("Scholar Station client (type 'exit' to exit)\n")

while True:
    user_input = input("You: ").strip()
    if not user_input or user_input.lower() == "exit":
        break

    response = requests.post(API_URL, json={
        "input": user_input,
        "chat_history": chat_history,
    })
    response.raise_for_status()

    data = response.json()
    print(f"\nScholar Station: {data['answer']}\n")
    chat_history = data["chat_history"]
