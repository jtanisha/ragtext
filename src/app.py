from data_loader import load_all_documents
from vectorstore import FaissVectorStore
from search import RAGSearch

# Example usage
if __name__ == "__main__":
    
    docs = load_all_documents("data")
    store = FaissVectorStore("faiss_store")
    #store.build_from_documents(docs)
    store.load()
    #print(store.query("What is attention mechanism?", top_k=3))
    rag_search = RAGSearch()
    query = "Based on investment trends and trade data, in which sectors does the India-Bahrain economic relationship show themost growth potential?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)
