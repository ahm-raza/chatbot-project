import os
from typing import List,Dict
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq
from fastapi.middleware.cors import CORSMiddleware


load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("API KEY for Groq is not set. Please set the GROQ_API_KEY environment variable.")


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Groq(api_key=GROQ_API_KEY)

class UserInput(BaseModel):
    message: str
    role: str = "user"
    conversation_id: str

class Conversation:
    def __init__(self):
        self.messages: List[Dict[str, str]] = [
            {"role": "system", "content": "You are a helpful assistant."}
        ]
        self.active: bool = True

conversations: Dict[str, Conversation] = {}


def query_groq_api(conversation: Conversation) -> str:
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=conversation.messages,
            temperature=1,
            max_tokens=1024,
            top_p=1,
            stream=True,
            stop=None
        )
        response = ""
        for chunk in completion:
            response += chunk.choices[0].delta.content or ""
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error querying Groq API: {str(e)}")
    
def get_or_create_conversation(conversation_id:str) -> Conversation:
    if conversation_id not in conversations:
        conversations[conversation_id] = Conversation()
    return conversations[conversation_id]


def classify_message(message: str) -> str:
    """
    Classify the incoming message into:
    - 'greeting': simple hello/hi messages
    - 'career': career-related queries
    - 'other': random/non-career questions
    """
    greetings = ["hi", "hello", "hey", "greetings"]
    career_keywords = [
        "career", "job", "resume", "interview", "skills", "developer", "internship",
        "portfolio", "freelance", "promotion", "learning", "tech", "software", "programming",
        "web development", "linkedin"
    ]

    normalized = message.lower().strip()

    if any(g in normalized for g in greetings):
        return "greeting"

    if any(keyword in normalized for keyword in career_keywords):
        return "career"

    return "other"

@app.post("/chat/")
async def chat(input: UserInput):
    conversation = get_or_create_conversation(input.conversation_id)

    if not conversation.active:
        raise HTTPException(
            status_code=400,
            detail="The chat session has ended. Please start a new session"
        )

    msg_type = classify_message(input.message)

    if msg_type == "greeting":
        response_text = "Hello! 👋 I’m your Career Navigator Chatbot. Ask me anything about careers, jobs, or learning paths."
    elif msg_type == "other":
        response_text = "I’m only here to help with career-related questions. Please ask something about careers, jobs, or learning paths."
    else:  # career-related
        conversation.messages.append({
            "role": input.role,
            "content": input.message
        })

        response_text = query_groq_api(conversation)

        conversation.messages.append({
            "role": "assistant",
            "content": response_text
        })

    return {
        "response": response_text,
        "conversation_id": input.conversation_id
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

