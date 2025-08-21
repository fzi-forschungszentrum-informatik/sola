import pathlib

import typer
from loguru import logger

from sola.data_manager import DataManager

app = typer.Typer()


@app.command(help="Add folder including subfolders to SOLA.")
def add(
    path_to_add: str = typer.Argument(
        help="Path in which the images are searched for.",
    ),
    path_database: str = typer.Option(
        str(pathlib.Path(__file__).resolve().parent / "database"),
        help="Path to the database.",
    ),
    batch_size: int = typer.Option(
        32,
        help="Batch size which is used by SOLA processing.",
    ),
    segmentation: bool = typer.Option(
        True,
        help="Panoptic segmentation is performed which allows to search on the object level.",
    ),
    file_extensions: list[str] = typer.Option(
        [
            "jpg",
            "png",
            "jpeg",
            "gif",
            "bmp",
        ],
        help="Images are searched based on the file extension.",
    ),
):
    data_manager = DataManager(pathlib.Path(path_database))
    data_manager.add_path(
        pathlib.Path(path_to_add),
        file_extensions,
        int(batch_size),
        segmentation,
    )


@app.command(
    help="Check if images in SOLA database still exist and remove non-existent entries."
)
def cleanup(
    path_database: str = typer.Option(
        str(pathlib.Path(__file__).resolve().parent / "database"),
        help="Path to the database.",
    ),
):
    data_manager = DataManager(pathlib.Path(path_database))
    data_manager.db.clean_up()


@app.command(help="Retrieve statistics of the data safed in SOLA.")
def stats(
    path_database: str = typer.Option(
        str(pathlib.Path(__file__).resolve().parent / "database"),
        help="Path to the database.",
    ),
):
    data_manager = DataManager(pathlib.Path(path_database))
    logger.info(data_manager.db.get_stats())


if __name__ == "__main__":
    app()
