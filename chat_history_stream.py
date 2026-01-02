import os

import azure.identity
import openai
from dotenv import load_dotenv

# Setup the OpenAI client to use either Azure, OpenAI.com, or Ollama API
load_dotenv(override=True)
API_HOST = os.getenv("API_HOST", "github")

if API_HOST == "azure":
    token_provider = azure.identity.get_bearer_token_provider(
        azure.identity.DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
    )
    client = openai.OpenAI(
        base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=token_provider,
    )
    MODEL_NAME = os.environ["AZURE_OPENAI_CHAT_DEPLOYMENT"]
elif API_HOST == "ollama":
    client = openai.OpenAI(base_url=os.environ["OLLAMA_ENDPOINT"], api_key="nokeyneeded")
    MODEL_NAME = os.environ["OLLAMA_MODEL"]
elif API_HOST == "github":
    client = openai.OpenAI(base_url="https://models.github.ai/inference", api_key=os.environ["GITHUB_TOKEN"])
    MODEL_NAME = os.getenv("GITHUB_MODEL", "openai/gpt-4o")
else:
    client = openai.OpenAI(api_key=os.environ["OPENAI_KEY"])
    MODEL_NAME = os.environ["OPENAI_MODEL"]


messages = [
    {"role": "system", "content": "I am a large language model."},
]

while True:
    try:
        question = input("\nYour question: ")
    except (EOFError, KeyboardInterrupt):
        print("\nGoodbye.")
        break

    print("Sending question...")
    messages.append({"role": "user", "content": question})

    # Try a streaming call; fall back to non-streaming if unsupported by the model/provider
    try:
        response_stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.7,
            stream=True,
        )
    except Exception:
        # Streaming not supported — use non-streaming call and warn the user
        print("(Streaming not supported by this model/provider; falling back to non-streaming)\n")
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.7,
            stream=False,
        )

        assistant_text = ""
        # Prefer attribute access (standard SDK objects), fall back to dict-like access
        if getattr(response, "choices", None):
            choice = response.choices[0]
            assistant_text = getattr(choice, "message", None) and getattr(choice.message, "content", None) or ""
        else:
            # dict-like shape
            assistant_text = (response.get("choices", [{}])[0].get("message", {}) or {}).get("content", "")

        print(assistant_text)
        messages.append({"role": "assistant", "content": assistant_text})
        continue

    print("\nAnswer: ")
    bot_response = ""

    # Some providers return a single response object even with stream=True; detect and handle that
    if not hasattr(response_stream, "__iter__"):
        # Non-iterable: treat as single response
        resp = response_stream
        if getattr(resp, "choices", None):
            choice = resp.choices[0]
            text = getattr(choice, "message", None) and getattr(choice.message, "content", None) or ""
        else:
            text = (resp.get("choices", [{}])[0].get("message", {}) or {}).get("content", "")

        if text:
            print(text)
            bot_response = text
    else:
        for event in response_stream:
            # Standard SDK streaming event
            if event.choices and getattr(event.choices[0].delta, "content", None):
                content = event.choices[0].delta.content
                if content:
                    print(content, end="", flush=True)
                    bot_response += content

    print("\n")
    messages.append({"role": "assistant", "content": bot_response})
