from langchain_google_genai import ChatGoogleGenerativeAI
from settings import GOOGLE_API_KEY

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.3
)

response = llm.invoke("Hello! Tell me who you are in one sentence.")

print(response.content)