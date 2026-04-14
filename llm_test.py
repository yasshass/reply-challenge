import requests
import dotenv
import os

url = "https://openrouter.ai/api/v1/chat/completions"
dotenv.load_dotenv()  # Load environment variables from .env file
headers = {
    "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}",
    "Content-Type": "application/json"
}

data = {
    "model": "openai/gpt-oss-120b:free",
    "messages": [
        {"role": "user", "content": "Explain embeddings simply"}
    ]
}

response = requests.post(url, headers=headers, json=data)

sprint(response.json()["choices"][0]["message"]["content"])
