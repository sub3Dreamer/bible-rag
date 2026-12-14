import inspect
from pathlib import Path

import chromadb


ROOT_DIR = Path(__file__).resolve().parents[1]

COLLECTION_NAME = "bible_krv_e5_small_ef500"


def main():
    client = chromadb.PersistentClient(
        path=str(ROOT_DIR / "data/chroma_local"),
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
    )

    print("=== ChromaDB Environment ===")
    print("Version:", chromadb.__version__)

    print("\n=== Collection Information ===")
    print("Name:", collection.name)
    print("ID:", collection.id)
    print("Count:", collection.count())
    print("Metadata:", collection.metadata)
    print("Configuration:", collection.configuration)

    print("\n=== Collection Modify API ===")
    print(inspect.signature(collection.modify))

    print("\n=== Collection Modify Documentation ===")
    print(inspect.getdoc(collection.modify))

    print("\n=== Create Collection API ===")
    print(inspect.signature(client.create_collection))


if __name__ == "__main__":
    main()