import argparse
from pathlib import Path

import chromadb


ROOT_DIR = Path(__file__).resolve().parents[1]

COLLECTION_NAME = "bible_krv_e5_small_ef500"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ef-search",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    if args.ef_search < 1:
        parser.error("ef-search must be positive.")

    client = chromadb.PersistentClient(
        path=str(ROOT_DIR / "data/chroma_local"),
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
    )

    before = collection.configuration["hnsw"]["ef_search"]

    collection.modify(
        configuration={
            "hnsw": {
                "ef_search": args.ef_search,
            }
        }
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
    )

    after = collection.configuration["hnsw"]["ef_search"]

    print("Collection:", collection.name)
    print("Before ef_search:", before)
    print("After ef_search:", after)

    if after != args.ef_search:
        raise RuntimeError("Configuration update failed.")

    print("Configuration updated successfully.")


if __name__ == "__main__":
    main()