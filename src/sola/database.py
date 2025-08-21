from collections import Counter
import pathlib
import uuid
from dataclasses import dataclass

import chromadb
import chromadb.errors
from huggingface_hub import delete_branch
import numpy as np
from loguru import logger


@dataclass
class QueryResult:
    """Result of a query to the database."""

    image_path: str
    label: str
    score: float


class Database:
    """Database for storing whole images, images of objects including metadata."""

    def __init__(self, path_database: pathlib.Path):
        self.path_database = path_database
        self.load_database()

    def get_stats(self) -> str:
        """Retrieve statistics of the data safed in SOLA."""
        num_total = self.collection.count()
        metadatas = self.collection.get()["metadatas"]

        # get length of set
        num_unique_images = len({x["image_path"] for x in metadatas})

        labels = [x["label"] for x in metadatas]

        count_labels = Counter(labels)

        return f"""Total number of entires: {num_total}
    Number of unique images: {num_unique_images}
    Number of objects: {count_labels}"""

    def get_unique_paths(self) -> list[str]:
        """Get paths of all images managed in the database."""
        metadatas = self.collection.get()["metadatas"]
        # returns the set
        return list({x["image_path"] for x in metadatas})

    def clean_up(self) -> None:
        """Check if images in SOLA database still exist and remove non-existent entries."""
        # build a dict where all ids belonging to a image_path are collected
        path2ids = dict()
        collection_data = self.collection.get()
        ids = collection_data["ids"]
        paths = [x["image_path"] for x in collection_data["metadatas"]]
        for entry_id, path in zip(ids, paths):
            if path in path2ids:
                path2ids[path].append(entry_id)
            else:
                path2ids[path] = [entry_id]

        # ids which should be deleted
        delete_ids = []
        for path, ids in path2ids.items():
            path = pathlib.Path(path)
            if not path.is_file():
                delete_ids.extend(ids)
                logger.info(
                    f"{len(ids)} ids will deleted because this file cannot be found: {path}"
                )

        if len(delete_ids) == 0:
            logger.info("Nothing to delete all image files still exist.")
            return

        # user must confirm deletion
        user_input = input("Type 'delete' if the entries should be deleted: ")
        if user_input == "delete":
            self.collection.delete(ids=delete_ids)
            logger.info(f"{len(delete_ids)} elements deleted.")
        else:
            logger.info("Cleanup work aborted.")

    def load_database(self) -> None:
        self.client = chromadb.PersistentClient(
            path=self.path_database,
        )
        logger.info(f"Try to create or load database from '{self.path_database}'.")
        self.collection = self.client.get_or_create_collection(name="collection")
        logger.info("Loaded or created database collection.")

        logger.info(f"There are {self.collection.count()} entries in the database.")

    def add_entries(
        self,
        image_paths: list[pathlib.Path],
        vectors,
        labels: list[str],
        scores: list[float],
    ) -> None:
        """Add a list of vectors and metadata to the database."""
        # randomly generate unique IDs
        ids = [str(uuid.uuid4()) for _ in range(len(image_paths))]
        metadatas = [
            {
                "image_path": str(path),
                "label": label,
                "score": score,
            }
            for path, label, score in zip(image_paths, labels, scores, strict=True)
        ]

        self.collection.add(
            embeddings=vectors,
            metadatas=metadatas,
            ids=ids,
        )
        logger.info(f"Added {len(metadatas)} entries to the database.")

    def query(self, query_vector: np.array, label: str, n: int) -> list[QueryResult]:
        """Execute a database query and return a list of QueryResults."""

        try:
            results = self.collection.query(
                query_embeddings=query_vector,
                where={"label": label},
                n_results=n,
            )
        except chromadb.errors.InternalError as e:
            error_text = (
                "Maybe there was new data added to SOLA. "
                "A restart of the GUI could fix this."
            )
            logger.error(error_text)
            raise Exception(error_text) from e

        logger.info(
            f"Database returned {len(results['metadatas'][0])} entires for the query: "
            f"{[x['image_path'] for x in results['metadatas'][0]]}",
        )

        return [
            QueryResult(image_path=x["image_path"], label=x["label"], score=x["score"])
            for x in results["metadatas"][0]
        ]
