
# ==========================================
# CONSTRUCTION PROJECT - SIMPLE RAG
# ==========================================

import os
from dotenv import load_dotenv

# LangChain imports
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate


 
# STEP 1: LOAD API KEY
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OpenAI API key not found in .env file")


# STEP 2: LOAD DOCUMENT
print("\nSTEP 1: Loading construction document...")
loader = TextLoader("sample_spec.txt")
documents = loader.load()
print("Document loaded successfully!")

# STEP 3: SPLIT DOCUMENT INTO CHUNKS
print("\nSTEP 2: Splitting document into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30
)
chunks = splitter.split_documents(documents)
print("Total chunks created:", len(chunks))

# STEP 4: CREATE EMBEDDINGS
print("\nSTEP 3: Creating embeddings...")
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)
print("Embeddings model initialized!")

# STEP 5: STORE IN VECTOR DATABASE
print("\nSTEP 4: Storing data in ChromaDB...")

vector_database = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="construction_rag"
)

print("Documents stored in vector database!")

# STEP 6: RETRIEVE RELEVANT INFORMATION
print("\nSTEP 5: Searching relevant information...")
question = (
    "What is the foundation depth of the building?"
)
#question = "What is the foundation depth of the building?"
# "What is the concrete grade and maximum load capacity for mechanical rooms?"
retriever = vector_database.as_retriever(
    search_kwargs={"k": 2}
)
relevant_documents = retriever.invoke(question)
print("Relevant document chunks retrieved!")

# Combine retrieved chunks into context
context = ""

for document in relevant_documents:
    context += document.page_content + "\n\n"


# STEP 7: CREATE PROMPT
print("\nSTEP 6: Preparing prompt for LLM...")

prompt = ChatPromptTemplate.from_template("""
You are a construction engineering assistant.

Answer the question using ONLY the information
provided in the document context.

If the answer is not available, say:
"I cannot find this information in the project documentation."

DOCUMENT CONTEXT:
{context}

ENGINEER QUESTION:
{question}

ANSWER:
""")

# STEP 8: GENERATE ANSWER USING LLM

print("\nSTEP 7: Generating answer using GPT...")

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# Insert context and question into the prompt

final_prompt = prompt.invoke({
    "context": context,
    "question": question
})

# Send prompt to GPT

response = llm.invoke(final_prompt)


# STEP 9: DISPLAY RESULT
print("\n======================================")
print("CONSTRUCTION RAG ASSISTANT")
print("======================================")

print("\nENGINEER QUESTION:")
print(question)

print("\nAI GENERATED ANSWER:")
print(response.content)

print("\n======================================")
print("SOURCE DOCUMENT CHUNKS:")
print("======================================")

for document in relevant_documents:
    print(document.page_content)
    print("--------------------------------------")
