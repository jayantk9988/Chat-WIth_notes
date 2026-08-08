from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from dotenv import load_dotenv
load_dotenv()
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
INDEX_PATH = "./faiss_index"
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

if os.path.exists(INDEX_PATH):
    print("Loading existing FAISS index from disk...")
    # allow_dangerous_deserialization=True is required by LangChain to load pickled docstores safely
    vectorstore = FAISS.load_local(
        INDEX_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
else:
    print("Generating embeddings and saving to disk...")
        # 1. Load document
    loader = PyPDFLoader("docs/AI-Short-Course-Sample-Material.pdf")
    docs = loader.load()

        # 2. Split document into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    splits = text_splitter.split_documents(docs)

        # 3. Create vector store and persist it locally
    vectorstore = FAISS.from_documents(
            
            documents=splits, 
            embedding=embeddings, 
        )
    vectorstore.save_local(INDEX_PATH)
    print("Vector store created successfully!")

query = "What software is required to be installed for Chapter 10 of the course?"
retrieved_docs = vectorstore.similarity_search(query, k=5)
context = "\n\n---\n\n".join([doc.page_content for doc in retrieved_docs])

prompt = f"""You are a precise AI assistant. Answer the user's question using strictly the retrieved context below.
If the answer is not contained within the context, state clearly: "I cannot find this in the document."

Context:
{context}

Question: {query}
Answer:"""

result = llm.invoke(prompt)
print("Enhanced Final Answer:\n")
print(result.content)
