from langchain_community.document_loaders import CSVLoader, DirectoryLoader, TextLoader, UnstructuredPDFLoader, PyPDFLoader
import os
import asyncio
import pickle
from typing import List, Tuple, Set
import re
from classify_topic import classify_topic




# def load_data(directory):
#     loader = DirectoryLoader(directory, glob="**/*.pdf",show_progress=True, loader_cls=PyPDFLoader,
#                                 use_multithreading=True,  # <-- This enables parallel loading
#                                 max_concurrency=4         # <-- Sets the number of parallel workers
#                                 )

#     print("Starting parallel load...")
#     docs = loader.load()
#     print("Loading complete.")    
    
#     unique_docs =[]
#     seen_contents = set()

#     for doc in docs:
#         if doc.page_content not in seen_contents:
#             unique_docs.append(doc)
#             seen_contents.add(doc.page_content)

#     unique_sources = set(doc.metadata['source'] for doc in unique_docs)

#     return unique_docs, seen_contents

# def main():
#     docs, sources = load_data("/Users/tejanand/Desktop/rag/datafolder")

#     # Save to disk
#     with open("documents.pkl", "wb") as f:
#         pickle.dump((docs, sources), f)

#     print(f"\nLoaded {len(docs)} unique document pages.")
#     print(f"From {len(sources)} unique PDF files:")
#     for source in sorted(list(sources)):
#         print(f" - {os.path.basename(source)}") # os.path.basename makes it cleaner

# if __name__ == "__main__":
#     main()


#==================

def load_data(directory: str) -> Tuple[List, Set[str]]:
    """
    Load PDFs from `directory` with DirectoryLoader using PyPDFLoader.
    Deduplicates pages by exact page_content. Adds inferred 'topic' metadata
    based on the filename (stored alongside the loader's metadata).
    
    Returns:
        unique_docs: list of langchain Document objects (deduped)
        unique_sources: set of source filenames (strings)
    """
    loader = DirectoryLoader(
        directory,
        glob="**/*.pdf",
        show_progress=True,
        loader_cls=PyPDFLoader,
        use_multithreading=True,
        max_concurrency=4,
    )

    docs = loader.load()

    unique_docs = []
    seen_contents = set()

    for doc in docs:
        if doc.page_content not in seen_contents:
            # --- ensure metadata always exists ---
            meta = doc.metadata if isinstance(doc.metadata, dict) else {}
            # --- ensure source path is valid ---
            source = meta.get("source") or getattr(doc, "source", None) or "unknown.pdf"
            source_filename = os.path.basename(str(source))
            # --- infer topic from filename ---
            topic = classify_topic(source_filename)
            # --- safely merge metadata without destroying existing keys ---
            doc.metadata = {**doc.metadata, "source": source_filename, "topic": topic}

            # --- final deduplication ---
            unique_docs.append(doc)
            seen_contents.add(doc.page_content)

    unique_sources = {
        (doc.metadata.get("source") if isinstance(doc.metadata, dict) else "unknown.pdf")
        for doc in unique_docs
    }
    return unique_docs, unique_sources


def main():
    docs, sources = load_data("/Users/tejanand/Desktop/rag/datafolder")
    
    for d in docs[:]:
        print(d.metadata.get("source"), d.metadata.get("topic"))
    # Save to disk
    with open("documents.pkl", "wb") as f:
        pickle.dump((docs, sources), f)

    print(f"\nLoaded {len(docs)} unique document pages.")
    print(f"From {len(sources)} unique PDF files:")
    for source in sorted(list(sources)):
        print(f" - {os.path.basename(source)}")

if __name__ == "__main__":
    main()


#========example how metadata looks like after loading========
# {
#   "page_content": "A black hole is a region of spacetime...",
#   "metadata": {"source": "blackhole.pdf", "topic": "space"}
# }

# So now your vector database is segmented by topics:

# 🪐 space

# 💰 finance

# 🧬 health
#====================