# uvicorn app:app --reload

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

from langchain_core.messages import HumanMessage, AIMessage

from agent import executor

app = FastAPI()


class Message(BaseModel):
    role: str  # "human" or "ai"
    content: str


class ChatRequest(BaseModel):
    input: str
    chat_history: List[Message] = []


class ChatResponse(BaseModel):
    answer: str
    chat_history: List[Message]


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    history = [
        HumanMessage(content=m.content) if m.role == "human" else AIMessage(content=m.content)
        for m in request.chat_history
    ]

    result = await executor.ainvoke({
        "input": request.input,
        "chat_history": history,
    })

    answer = result["output"]

    updated_history = request.chat_history + [
        Message(role="human", content=request.input),
        Message(role="ai", content=answer),
    ]

    return ChatResponse(answer=answer, chat_history=updated_history)
