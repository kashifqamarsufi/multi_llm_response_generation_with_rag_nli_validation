"""
Context Processor (RAG)

Processes retrieved web documents into
high-quality evidence for verification.

Pipeline

Retrieved Documents
        │
        ▼
Extract Content
        │
        ▼
Chunk Documents
        │
        ▼
Generate Embeddings
        │
        ▼
Build FAISS Index
        │
        ▼
Retrieve Top-k Chunks
        │
        ▼
Return Context
"""

import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ContextProcessor:

    def __init__(

        self,

        chunk_size=500,

        chunk_overlap=100

    ):

        self.embedder = SentenceTransformer(

            "all-MiniLM-L6-v2"

        )

        self.splitter = RecursiveCharacterTextSplitter(

            chunk_size=chunk_size,

            chunk_overlap=chunk_overlap

        )

    # ---------------------------------------------------
    # Extract all text
    # ---------------------------------------------------

    def extract_documents(

        self,

        documents

    ):

        texts = []

        metadata = []

        for doc in documents:

            content = doc.get(

                "content",

                ""

            ).strip()

            if len(content) < 50:

                continue

            texts.append(content)

            metadata.append(

                {

                    "title":

                        doc.get("title"),

                    "url":

                        doc.get("url")

                }

            )

        return texts, metadata

    # ---------------------------------------------------
    # Chunking
    # ---------------------------------------------------

    def create_chunks(

        self,

        texts,

        metadata

    ):

        chunks = []

        chunk_metadata = []

        for text, meta in zip(

            texts,

            metadata

        ):

            split = self.splitter.split_text(

                text

            )

            for chunk in split:

                chunks.append(chunk)

                chunk_metadata.append(meta)

        return chunks, chunk_metadata

    # ---------------------------------------------------
    # Embeddings
    # ---------------------------------------------------

    def create_embeddings(

        self,

        chunks

    ):

        embeddings = self.embedder.encode(

            chunks,

            convert_to_numpy=True,

            normalize_embeddings=True

        )

        return embeddings.astype(

            np.float32

        )

    # ---------------------------------------------------
    # Build FAISS
    # ---------------------------------------------------

    def build_index(

        self,

        embeddings

    ):

        dimension = embeddings.shape[1]

        index = faiss.IndexFlatIP(

            dimension

        )

        index.add(

            embeddings

        )

        return index

    # ---------------------------------------------------
    # Retrieve Context
    # ---------------------------------------------------

    def retrieve(

        self,

        query,

        chunks,

        metadata,

        index,

        top_k=5

    ):

        query_embedding = self.embedder.encode(

            [query],

            convert_to_numpy=True,

            normalize_embeddings=True

        ).astype(np.float32)

        scores, indices = index.search(

            query_embedding,

            top_k

        )

        retrieved = []

        similarities = []

        for score, idx in zip(

            scores[0],

            indices[0]

        ):

            if idx == -1:

                continue

            retrieved.append(

                {

                    "chunk": chunks[idx],

                    "score": float(score),

                    "title":

                        metadata[idx]["title"],

                    "url":

                        metadata[idx]["url"]

                }

            )

            similarities.append(

                float(score)

            )

        confidence = (

            float(np.mean(similarities))

            if similarities

            else 0.0

        )

        return {

            "context":

                "\n\n".join(

                    [

                        item["chunk"]

                        for item in retrieved

                    ]

                ),

            "retrieved_chunks":

                retrieved,

            "retrieval_confidence":

                confidence

        }

    # ---------------------------------------------------
    # Complete Pipeline
    # ---------------------------------------------------

    def process(

        self,

        query,

        documents,

        top_k=5

    ):

        texts, metadata = self.extract_documents(

            documents

        )

        chunks, chunk_metadata = self.create_chunks(

            texts,

            metadata

        )

        embeddings = self.create_embeddings(

            chunks

        )

        index = self.build_index(

            embeddings

        )

        result = self.retrieve(

            query,

            chunks,

            chunk_metadata,

            index,

            top_k

        )

        result["num_documents"] = len(texts)

        result["num_chunks"] = len(chunks)

        return result