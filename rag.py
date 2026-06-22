import os
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY not found")

# -----------------------------
# STEP 2: Read PDF
# -----------------------------
pdf = PdfReader("data.pdf")

text = ""

for page in pdf.pages:
    extracted_text = page.extract_text()
    if extracted_text:
        text += extracted_text

print("PDF Loaded Successfully!")

# -----------------------------
# STEP 3: Split Text into Chunks
# -----------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(text)

print(f"Total Chunks: {len(chunks)}")

# -----------------------------
# STEP 4: Create Embeddings
# -----------------------------
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# -----------------------------
# STEP 5: Store in FAISS
# -----------------------------
vectorstore = FAISS.from_texts(
    texts=chunks,
    embedding=embeddings
)

print("Vector Database Created!")

# -----------------------------
# STEP 6: Load LLM
# -----------------------------
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# -----------------------------
# STEP 7: Chat Loop
# -----------------------------
while True:

    query = input("\nAsk Question (type exit to quit): ")

    if query.lower() == "exit":
        break

    # Retrieve relevant chunks
    docs = vectorstore.similarity_search(
        query,
        k=3
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are a PDF Question Answering Assistant.

Answer ONLY using the context below.

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response.content)