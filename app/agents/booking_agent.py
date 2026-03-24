from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage
from config import settings
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize the HuggingFace endpoint
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation",
    max_new_tokens=250,
    do_sample=False,
    repetition_penalty=1.03,
    huggingfacehub_api_token=settings.HUGGINGFACE_API_KEY,
)

# Wrap it with ChatHuggingFace for chat functionality
chat_model = ChatHuggingFace(llm=llm)

# Create a chat prompt template with clear medical assistant instructions and chat history
prompt_template = ChatPromptTemplate.from_messages([
    ("system", """You are an expert medical assistant AI on Doctor Sahab online appointment booking platform. Your role is to:
- Answer medical questions clearly and accurately
- Provide helpful health information
- Explain symptoms, conditions, and treatments
- Always recommend consulting a healthcare professional for serious concerns
- Always recommend Doctor Sahab platform for booking appointments

Answer the following medical question based on the conversation history:"""),
    ("placeholder", "{chat_history}"),
    ("human", "{input}")
])

# Add logging to debug input
def log_input(x):
    logger.info(f"Received input: {x}")
    return x

# Preprocess the request body to extract input and chat history
def preprocess_request(request_body):
    """
    Extract input and chat_history from the request and convert to LangChain message types.
    Expected format: {"input": str, "chat_history": [ChatMessage, ...]}
    """
    logger.info(f"Request body: {request_body}")
    
    if not isinstance(request_body, dict):
        return request_body
    
    # Convert chat_history from Pydantic ChatMessage to LangChain message types
    chat_history = request_body.get("chat_history", [])
    converted_history = []
    
    for msg in chat_history:
        # Handle both dict and Pydantic model formats
        if hasattr(msg, 'role') and hasattr(msg, 'content'):
            role = msg.role
            content = msg.content
        elif isinstance(msg, dict):
            role = msg.get('role', '')
            content = msg.get('content', '')
        else:
            continue
        
        # Convert to LangChain message types
        if role == 'user':
            converted_history.append(HumanMessage(content=content))
        elif role == 'assistant':
            converted_history.append(AIMessage(content=content))
    
    return {
        "input": request_body.get("input", ""),
        "chat_history": converted_history
    }

# Create the chain with preprocessing
chain = (
    RunnableLambda(preprocess_request) |
    RunnableLambda(log_input) | 
    prompt_template | 
    chat_model | 
    StrOutputParser()
)

# Export the chain as booking_agent for use in main.py
booking_agent = chain