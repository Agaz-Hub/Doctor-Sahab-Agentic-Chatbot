from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langserve import add_routes
from agents.booking_agent import booking_agent
from pydantic import BaseModel, Field
from typing import List, Optional

# Define the chat message schema
class ChatMessage(BaseModel):
    role: str = Field(..., description="The role of the message sender (user or assistant)")
    content: str = Field(..., description="The content of the message")

# Define the nested input schema (this is what the chain expects directly)
class MedicalQuery(BaseModel):
    input: str = Field(..., description="The medical question or query from the user")
    chat_history: Optional[List[ChatMessage]] = Field(default=[], description="The chat history")

app = FastAPI(
  title="Medical Assistant API",
  description="An API for a medical assistant using LangChain and HuggingFace models.",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

add_routes(
    app,
    booking_agent,
    path="/booking",
    input_type=MedicalQuery,
)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=8001)