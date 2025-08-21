import pathlib

from loguru import logger
from PIL import Image
from tqdm import tqdm

from sola.clip_wrapper import images2vec, text2vec
from sola.database import Database, QueryResult
from sola.panoptic_segmentation import run_segmentation


class DataManager:
    """Manages the interaction between CLIP, panoptic segmentation and user requests."""

    def __init__(self, path_database: pathlib.Path):
        self.db = Database(path_database)

    def add_path(
        self,
        path_to_add: pathlib.Path,
        file_extensions: list[str],
        batch_size: int,
        perform_segmentation: bool,
    ) -> None:
        """Add images in a folder recursivly to SOLA if they are not already in the database."""
        found_paths = [
            str(path)
            for ext in file_extensions
            for path in path_to_add.rglob(f"*.{ext}", case_sensitive=False)
        ]
        logger.info(f"Found {len(found_paths)} image paths.")
        # ignore paths which already exist in the database
        paths_in_db = self.db.get_unique_paths()
        new_image_paths = list(set(found_paths) - set(paths_in_db))
        if len(new_image_paths) < len(found_paths):
            num_diff = len(found_paths) - len(new_image_paths)
            logger.info(
                f"{num_diff} images are already managed in SOLA and will be ignored.",
            )
        logger.info(f"{new_image_paths} will be added to SOLA.")
        self.process_image_paths(new_image_paths, batch_size, perform_segmentation)

    def query(self, query_text: str, label: str, n: int) -> list[QueryResult]:
        """Process a user query and returning the results from the database."""
        logger.info(f"Start query. Query text: '{query_text}' Label: '{label}'.")
        query_vector = text2vec(query_text)
        query_results = self.db.query(query_vector, label, n)
        # the results should be unique with regard to the image path
        # an image can be returned several times if the same object
        # appears several times in the image
        added_path = set()
        query_results = [
            r
            for r in query_results
            if (r.image_path not in added_path and not added_path.add(r.image_path))
        ]
        return query_results

    def process_image_paths(
        self,
        image_paths: list[pathlib.Path],
        batch_size: int,
        perform_segmentation: bool,
    ) -> None:
        """Manages and batches the processing of a list of image paths."""
        logger.info(f"Start to add images with batchsize {batch_size}.")
        logger.info(f"Panoptic segmentation will be applied: {perform_segmentation}.")
        for i in tqdm(range(0, len(image_paths), batch_size)):
            batch_image_paths = image_paths[i : i + batch_size]
            logger.info(f"Image paths which will be added next: {batch_image_paths}.")

            # load image batch and convert to RGB
            images = [
                Image.open(image_path).convert("RGB")
                for image_path in batch_image_paths
            ]

            if perform_segmentation:
                segmentation_results = run_segmentation(images)

                for image_path, image, segmentation_result in zip(
                    batch_image_paths,
                    images,
                    segmentation_results,
                    strict=True,
                ):
                    # also embed the whole image
                    segmentation_result.object_images.append(image)
                    segmentation_result.labels.append("whole")
                    segmentation_result.scores.append(1.0)
                    object_images = segmentation_result.object_images
                    labels = segmentation_result.labels
                    scores = segmentation_result.scores

                    vectors = images2vec(object_images)

                    paths = [image_path for _ in range(len(labels))]

                    self.db.add_entries(paths, vectors, labels, scores)
            else:
                paths = list(batch_image_paths)
                vectors = images2vec(images)
                # add only the whole images if no_segmentation is requested
                labels = ["whole" for _ in range(len(paths))]
                scores = [1.0 for _ in range(len(paths))]
                self.db.add_entries(paths, vectors, labels, scores)
