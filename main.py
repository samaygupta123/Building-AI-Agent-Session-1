import os
import sys
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings 
from langchain_classic.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA

# Fix Unicode encoding for Windows console
if sys.stdout.encoding != 'utf-8':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
class LocalRAGSystem:
    def __init__(self):
        print("Initializing RAg system..")
        load_dotenv()
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        self.groq_key = os.getenv("GROQ_API_KEY")
    
        if not self.gemini_key or not self.groq_key:
            raise ValueError("Missing API keys in .env file")
        print("API Keys loaded successfully.")

        self.splits = None
    
    def ingest_document(self, file_path):
        print(f"loading document from {file_path}")
        loader = PyPDFLoader(file_path)
        doc = loader.load()

        print("splitting document")
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
        self.splits = splitter.split_documents(doc)
        print(f"Split into {len(self.splits)} chunks")
    
    def setup_database(self):
        if not self.splits:
            raise ValueError("No document splits available. Please ingest a document first.")
        print("Initializing embeddings and Chroma database...")
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=self.gemini_key)
        self.vector_store = Chroma(
            embedding_function=embeddings,
            persist_directory="./chroma_db",
            collection_name="scholarship_docs"
        )
        self.vector_store.add_documents(self.splits)
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 2})
        
    def setup_llm_chain(self):
        print("initializing groq llm")
        llm = ChatGroq(
            model="openai/gpt-oss-20b",
            api_key=self.groq_key,
            temperature=0.3,
        )
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=self.retriever,
            return_source_documents=True
        )
        print("pipline is ready")
    def ask(self, query):
        print(f"\n Asking: {query}")
        response = self.qa_chain.invoke({"query": query})
        print(f"Answer: {response['result']}\n")

if __name__ == "__main__":
    rag = LocalRAGSystem()
    rag.ingest_document("./scholarship_info.pdf")
    rag.setup_database()
    rag.setup_llm_chain()
    rag.ask("who is eligible for the scholarship?")