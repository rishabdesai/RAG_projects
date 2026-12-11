

``bash
Construction document (sample_spec.txt)
 
Text splittin (RecursiveCharacterTextSplitter)

Embedding generation (OpenAI text-embedding-3-small)

ChromaDB (Vector storage)

Engineer question (What is the concrete grade?)

Similarity search (Retrieve top 2 relevant chunks)

Prompt augmentation (Question + retrieved context)

GPT-4o-mini (Answer generation)

Final answer (Construction engineering response)

```

```bash
1 Document Loading
TextLoader reads sample_spec.txt

2 Chunking
Splits document into smaller sections

3 Embedding
OpenAI converts chunks into vectors

4 Vector Database
Chroma stores vectors and text

5 Retrieval
Finds relevant chunks for the question

6 Prompt Augmentation
Adds retrieved context to the prompt

7 Generation
GPT generates the final answer

```
| Component          | Recommended import                   |
|--------------------|--------------------------------------|
| ChatPromptTemplate | langchain_core.prompts               |
| OpenAIEmbeddings   | langchain_openai                     |
| ChatOpenAI         | langchain_openai                     |
| Chroma             | langchain_community.vectorstores     |
| TextLoader         | langchain_community.document_loaders |


| Code                           | Technical concept   | Simple explanation            |
|--------------------------------|---------------------|-------------------------------|
| TextLoader                     | Document ingestion  | Reads documents               |
| RecursiveCharacterTextSplitter | Chunking            | Divides documents             |
| OpenAIEmbeddings               | Embedding model     | Converts text into vectors    |
| Chroma                         | Vector database     | Stores embeddings             |
| as_retriever()                 | Retriever           | Searches relevant information |
| k=2                            | Top-K retrieval     | Retrieves two relevant chunks |
| ChatPromptTemplate             | Prompt augmentation | Combines context and question |
| ChatOpenAI                     | LLM                 | Generates the answer          |
