from typing import List, Any

from langchain_experimental.text_splitter import SemanticChunker

from langchain_huggingface import HuggingFaceEmbeddings  # Required to wrap the model for LangChain

from sentence_transformers import SentenceTransformer

import numpy as np

from data_loader import load_all_documents
 
class EmbeddingPipeline:

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):

        # Store model name and load the base SentenceTransformer model

        self.model_name = model_name

        self.model = SentenceTransformer(model_name)

        # Wrap the model for LangChain's SemanticChunker compatibility

        self.langchain_embeddings = HuggingFaceEmbeddings(model_name=model_name)

        print(f"[INFO] Loaded embedding model: {model_name}")
 
    def chunk_documents(self, documents: List[Any]) -> List[Any]:

        # Initialize the Semantic Chunker using the wrapped embedding model

        # You can adjust breakpoint_threshold_type (e.g., "percentile", "standard_deviation", "interquartile")

        splitter = SemanticChunker(

            self.langchain_embeddings, 

            breakpoint_threshold_type="percentile"

        )

        chunks = splitter.split_documents(documents)

        print(f"[INFO] Split {len(documents)} documents into {len(chunks)} chunks semantically.")

        return chunks
 
    def embed_chunks(self, chunks: List[Any]) -> np.ndarray:

        texts = [chunk.page_content for chunk in chunks]

        print(f"[INFO] Generating embeddings for {len(texts)} chunks...")

        embeddings = self.model.encode(texts, show_progress_bar=True)

        print(f"[INFO] Embeddings shape: {embeddings.shape}")

        return embeddings
 
# Example usage

if __name__ == "__main__":

    docs = load_all_documents("data")

    emb_pipe = EmbeddingPipeline()

    chunks = emb_pipe.chunk_documents(docs)

    embeddings = emb_pipe.embed_chunks(chunks)

    print("[INFO] Example embedding:", embeddings[0] if len(embeddings) > 0 else None)
 