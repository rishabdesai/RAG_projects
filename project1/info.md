# Construction Project RAG Assistant – Version 1

## 1. Project Overview

This project demonstrates a basic Retrieval-Augmented Generation (RAG) application using Python, LangChain, OpenAI and ChromaDB.

The application reads construction project information from a text document, converts the information into numerical vectors, stores those vectors in a vector database, retrieves relevant information based on an engineer's question, and uses an LLM to generate an answer.

### Objective

To help construction engineers retrieve relevant information from project documentation without manually searching through the entire document.

### Example

An engineer wants to know:

**Question:** What is the concrete grade and maximum load capacity for mechanical rooms?

Instead of manually searching the construction specification, the RAG application retrieves the relevant information and generates an answer.

---

## 2. Technologies Used

| Technology                     | Purpose                                              |
| ------------------------------ | ---------------------------------------------------- |
| Python                         | Main programming language                            |
| LangChain                      | Connects different components of the RAG application |
| TextLoader                     | Loads the construction document                      |
| RecursiveCharacterTextSplitter | Divides large documents into smaller chunks          |
| OpenAI Embeddings              | Converts text into numerical vectors                 |
| ChromaDB                       | Stores and searches vector embeddings                |
| OpenAI GPT-4o-mini             | Generates answers                                    |
| ChatPromptTemplate             | Prepares instructions and context for the LLM        |
| Python-dotenv                  | Reads API keys from the .env file                    |

---

## 3. Project Architecture

The application follows two main activities:

1. Document ingestion (preparing and storing information).
2. Question answering (retrieving information and generating answers).

### Overall RAG Workflow

```text
          CONSTRUCTION DOCUMENT
             sample_spec.txt
                   |
                   v
            DOCUMENT LOADING
               TextLoader
                   |
                   v
              CHUNKING
    RecursiveCharacterTextSplitter
                   |
                   v
           EMBEDDING GENERATION
            OpenAI Embeddings
                   |
                   v
            VECTOR DATABASE
                ChromaDB
                   |
                   |
             ENGINEER QUESTION
                   |
                   v
             QUERY RETRIEVAL
            Similarity Search
                   |
                   v
          RELEVANT DOCUMENT CHUNKS
                   |
                   v
          PROMPT AUGMENTATION
           Question + Context
                   |
                   v
              LLM (GPT)
                   |
                   v
            GENERATED ANSWER

```

---

## 4. Detailed Execution Sequence

## Step 1: Load Environment Variables

### Python code

```python
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

```

### What happens?

The application reads the OpenAI API key from the `.env` file.

We do not directly write the API key inside the Python code.

### Technical terms

| Term                 | Explanation                                       |
| -------------------- | ------------------------------------------------- |
| Environment Variable | A variable stored outside the application code    |
| .env                 | File containing configuration values and API keys |
| load_dotenv()        | Reads values from the .env file                   |
| os.getenv()          | Retrieves a particular environment variable       |

**Why is this required?**

It keeps sensitive credentials separate from the application code.

---

## Step 2: Document Loading (Document Ingestion)

### Python code

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("sample_spec.txt")

documents = loader.load()

```

### What happens?

The application reads the construction project information from `sample_spec.txt`.

For example, the document may contain:

- Project name.
- Foundation specifications.
- Concrete grade.
- Maximum floor load capacity.
- Safety requirements.
- Building approval details.

The loader reads the content and converts it into a LangChain Document object.

### Technical terms

| Term               | Explanation                                                  |
| ------------------ | ------------------------------------------------------------ |
| Document Ingestion | Bringing external information into the RAG system            |
| TextLoader         | Reads text files                                             |
| Document Object    | Stores document content and metadata                         |
| Metadata           | Additional information such as document name and page number |

**Why is this required?**

The LLM cannot automatically access our local project documents. We first need to load the information into the application.

---

## Step 3: Document Chunking

### Python code

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30
)

chunks = splitter.split_documents(documents)

```

### What happens?

Large documents are divided into smaller sections called chunks.

For example:

Original document:

```text
Project Name: Apex Commercial Tower

Foundation: Reinforced concrete deep-pile
foundation extending 25 meters.

Concrete Grade: C40/50.

Maximum Floor Load:
Office Areas: 5.0 kN/m2
Mechanical Rooms: 7.5 kN/m2.

```

The application divides this information into smaller sections.

### Technical terms

| Term                | Explanation                                                                         |
| ------------------- | ----------------------------------------------------------------------------------- |
| Chunking            | Dividing large documents into smaller sections                                      |
| Chunk Size          | Maximum size of each text section                                                   |
| Chunk Overlap       | Repeated text between neighbouring chunks                                           |
| Recursive Splitting | Splits text using different separators while trying to preserve meaningful sections |

### Why use chunking?

1. Large documents are difficult to search efficiently.
2. Smaller chunks help retrieve relevant information.
3. Relevant chunks can be supplied to the LLM without sending the entire document.

### Understanding chunk size and overlap

In our example:

```python
chunk_size=200
chunk_overlap=30

```

- Each chunk aims to contain approximately 200 characters.
- Approximately 30 characters are repeated between neighbouring chunks.

**Interview point:** Chunking improves retrieval by dividing large documents into manageable and searchable sections.

---

## Step 4: Embedding Generation

### Python code

```python
from langchain_openai import OpenAIEmbeddings

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

```

### What happens?

An embedding model converts text into a numerical representation called a vector.

For example:

```text
Text:
Concrete Grade C40/50

```

The embedding model converts the text into a numerical vector.

```text
[0.021, -0.154, 0.342, 0.087, ...]

```

This is an illustrative vector, not the actual output for this sentence.

### Technical terms

| Term              | Explanation                                  |
| ----------------- | -------------------------------------------- |
| Embedding         | Numerical representation of text             |
| Embedding Model   | AI model that converts text into vectors     |
| Vector            | An array of numerical values                 |
| Semantic Meaning  | Meaning or context represented by text       |
| Vector Similarity | Measures how closely two vectors are related |

### Why are embeddings required?

Traditional keyword search looks for matching words.

Semantic search looks for similar meanings.

For example:

Question:

"What is the specified concrete strength?"

Document:

"Concrete Grade C40/50."

Even though the wording is different, semantic search can identify that these texts are related.

**Interview point:** Embeddings allow the system to search based on meaning rather than relying only on exact keyword matches.

---

## Step 5: Store Information in ChromaDB

### Python code

```python
from langchain_community.vectorstores import Chroma

vector_database = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="construction_rag"
)

```

### What happens?

ChromaDB stores:

1. Original text chunks.
2. Their numerical embeddings.
3. Associated metadata.

The database makes it possible to search for relevant information later.

### Technical terms

| Term            | Explanation                                       |
| --------------- | ------------------------------------------------- |
| Vector Database | Database designed to store and search vectors     |
| ChromaDB        | Vector database used in this project              |
| Collection      | A logical group of stored records                 |
| Vector Storage  | Saving numerical embeddings                       |
| Metadata        | Additional information associated with each chunk |

### Why ChromaDB?

It provides a simple way to store embeddings and perform similarity searches.

Other popular vector databases include:

- Pinecone
- FAISS
- Weaviate
- Milvus

**Interview point:** ChromaDB stores document embeddings and allows the application to retrieve information based on semantic similarity.

---

## 5. Question Answering Pipeline

The previous steps prepare the knowledge base.

Now the engineer can ask questions.

## Step 6: User Query and Retrieval

### Python code

```python
question = (
    "What is the concrete grade and maximum "
    "load capacity for mechanical rooms?"
)

retriever = vector_database.as_retriever(
    search_kwargs={"k": 2}
)

relevant_documents = retriever.invoke(question)

```

### What happens?

The engineer enters a question.

The retriever searches ChromaDB and identifies the two most relevant document chunks.

These chunks are returned as the retrieval result.

### Technical terms

| Term              | Explanation                                 |
| ----------------- | ------------------------------------------- |
| Query             | Question entered by the user                |
| Retriever         | Component that searches the vector database |
| Similarity Search | Finds information with similar meaning      |
| Top-K Retrieval   | Returns the K most relevant results         |
| K = 2             | Retrieves two relevant chunks               |

### Why is retrieval required?

Instead of sending the entire construction document to GPT, we retrieve only the information relevant to the engineer's question.

This makes the process more focused and reduces unnecessary context.

**Interview point:** Retrieval identifies the most relevant document chunks based on the user's question.

---

## Step 7: Prepare Context

### Python code

```python
context = ""

for document in relevant_documents:
    context += document.page_content + "\n\n"

```

### What happens?

The retrieved document chunks are combined into one text block called context.

Example:

```text
Concrete Grade: C40/50.

Maximum Floor Load:
Office Areas: 5.0 kN/m2
Mechanical Rooms: 7.5 kN/m2.

```

This context will be provided to GPT.

### Technical terms

| Term             | Explanation                                     |
| ---------------- | ----------------------------------------------- |
| Context          | Relevant information retrieved from documents   |
| Context Assembly | Combining retrieved chunks                      |
| Grounding        | Providing factual source information to the LLM |

**Why is this required?**

GPT needs the relevant project information to answer questions about our private construction documentation.

---

## Step 8: Prompt Augmentation

### Python code

```python
from langchain_core.prompts import ChatPromptTemplate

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

```

### What happens?

We prepare a prompt containing:

1. Instructions for GPT.
2. Retrieved document context.
3. Engineer's question.

The placeholders `{context}` and `{question}` are replaced with actual information at runtime.

### Technical terms

| Term                | Explanation                                 |
| ------------------- | ------------------------------------------- |
| Prompt              | Instructions provided to an LLM             |
| Prompt Template     | Reusable structure for preparing prompts    |
| Prompt Augmentation | Adding retrieved information to the prompt  |
| Grounded Response   | Answer based on supplied source information |

### Why is this required?

Without context, GPT may answer using general knowledge or make assumptions.

By providing relevant construction documentation, we guide GPT to answer based on the available project information.

**Interview point:** Prompt augmentation combines retrieved context and the user's question before sending them to the LLM.

---

## Step 9: LLM Response Generation

### Python code

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

final_prompt = prompt.invoke({
    "context": context,
    "question": question
})

response = llm.invoke(final_prompt)

```

### What happens?

The prepared prompt is sent to OpenAI GPT-4o-mini.

The LLM reads:

- The instructions.
- Retrieved construction information.
- Engineer's question.

It then generates a natural-language answer.

### Technical terms

| Term            | Explanation                                |
| --------------- | ------------------------------------------ |
| LLM             | Large Language Model                       |
| GPT             | Generative Pre-trained Transformer         |
| Generation      | Producing a response using the LLM         |
| Temperature     | Controls randomness in generated responses |
| Temperature = 0 | Encourages more consistent responses       |

### Example response

```text
The concrete grade is C40/50.

The maximum floor load capacity for
mechanical equipment rooms is 7.5 kN/m2.

```

**Interview point:** The LLM generates an answer using the retrieved information supplied through the augmented prompt.

---

## Step 10: Display the Answer

### Python code

```python
print("ENGINEER QUESTION:")
print(question)

print("AI GENERATED ANSWER:")
print(response.content)

```

### What happens?

The application displays:

1. The engineer's original question.
2. The AI-generated answer.

It also displays the retrieved document chunks for basic source inspection.

---

## 6. Complete RAG Process – Two Main Phases

An important concept for interviews is that RAG has two major phases.

## Phase 1: Indexing / Ingestion (Before Questions)

| Sequence | Activity             | Output                  |
| -------- | -------------------- | ----------------------- |
| 1        | Document loading     | Loaded documents        |
| 2        | Chunking             | Smaller text sections   |
| 3        | Embedding generation | Numerical vectors       |
| 4        | Vector storage       | Data stored in ChromaDB |

This phase prepares the knowledge base.

## Phase 2: Retrieval and Generation (When User Asks)

| Sequence | Activity            | Output                         |
| -------- | ------------------- | ------------------------------ |
| 1        | User query          | Engineer's question            |
| 2        | Retrieval           | Relevant document chunks       |
| 3        | Context preparation | Combined retrieved information |
| 4        | Prompt augmentation | Context + question             |
| 5        | LLM generation      | Natural-language answer        |

This phase answers the engineer's question.

---

## 7. Important RAG Interview Questions

### Q1. What is RAG?

RAG stands for Retrieval-Augmented Generation.

It is a technique where an LLM retrieves relevant information from external documents before generating an answer.

### Q2. Why do we need RAG?

LLMs have limitations when answering questions about private, updated or company-specific information.

RAG provides relevant external information at runtime.

### Q3. What are embeddings?

Embeddings are numerical representations of text that capture semantic meaning.

They help the system find information based on meaning.

### Q4. What is a vector database?

A vector database stores numerical embeddings and allows similarity-based searches.

We use ChromaDB in this project.

### Q5. What is chunking?

Chunking divides large documents into smaller text sections to improve retrieval.

### Q6. What is similarity search?

It finds document chunks that are semantically similar to the user's question.

### Q7. What is Top-K retrieval?

It determines how many relevant document chunks should be returned.

In our project, K = 2.

### Q8. What is prompt augmentation?

It means adding retrieved document information to the LLM prompt along with the user's question.

### Q9. Does RAG require retraining the LLM?

No. RAG provides external information at runtime without requiring model retraining.

### Q10. Does RAG completely eliminate hallucinations?

No. It can reduce hallucinations by grounding answers in retrieved documents, but it cannot guarantee complete accuracy.

---

## 8. Limitations of Version 1

This is a learning project, not yet a production-ready construction assistant.

| Current limitation       | Future improvement                 |
| ------------------------ | ---------------------------------- |
| Reads only one text file | Support multiple PDFs              |
| Fixed engineer question  | Interactive question input         |
| Temporary vector storage | Persistent ChromaDB                |
| No graphical interface   | Streamlit dashboard                |
| Basic similarity search  | Hybrid search and reranking        |
| No OCR                   | Scanned PDF and drawing processing |
| No BOQ extraction        | Structured quantity takeoff        |
| Basic source display     | Document and page citations        |

---

## 9. Future Development Roadmap

| Version   | Features                                                          |
| --------- | ----------------------------------------------------------------- |
| Version 1 | Basic RAG using text document                                     |
| Version 2 | Multiple PDF ingestion and persistent ChromaDB                    |
| Version 3 | Streamlit interface and dashboard                                 |
| Version 4 | BOQ extraction and quantity analytics                             |
| Version 5 | Drawing understanding using OCR and vision models                 |
| Version 6 | Advanced RAG with hybrid search, reranking and metadata filtering |

---

## 10. Interview-Ready Project Explanation

**Question: Explain the RAG project you developed.**

I developed a basic Retrieval-Augmented Generation application using Python, LangChain, OpenAI and ChromaDB.

The objective was to help construction engineers retrieve project-specific information from construction documentation.

First, I loaded the construction specification using LangChain's TextLoader.

Then I divided the document into smaller chunks using RecursiveCharacterTextSplitter.

I converted these chunks into numerical embeddings using OpenAI's embedding model and stored them in ChromaDB.

When an engineer asks a question, the application performs semantic similarity search and retrieves the most relevant document chunks.

I then combine the retrieved information with the engineer's question using a prompt template and send it to GPT-4o-mini.

Finally, the LLM generates a natural-language answer based on the retrieved construction information.

This approach helps engineers access project information without manually searching through large documents.

---

## 11. Key Takeaway

Remember this simple sequence:

**Load → Split → Embed → Store → Retrieve → Augment → Generate**

| Activity | Remember                           |
| -------- | ---------------------------------- |
| Load     | Read the documents                 |
| Split    | Divide documents into chunks       |
| Embed    | Convert chunks into vectors        |
| Store    | Save vectors in ChromaDB           |
| Retrieve | Find relevant chunks               |
| Augment  | Combine context and question       |
| Generate | Produce the final answer using GPT |

This is the fundamental architecture of a basic RAG application.