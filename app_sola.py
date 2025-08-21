import argparse
import base64
import pathlib

import streamlit as st
from loguru import logger

from sola.data_manager import DataManager
from sola.panoptic_segmentation import get_labels


@st.cache_resource
def load_readme() -> str:
    with open(
        pathlib.Path(__file__).resolve().parent / "README.md",
        encoding="utf8",
    ) as file:
        readme = file.read()
    return readme


if __name__ == "__main__":
    st.set_page_config(layout="wide")

    parser = argparse.ArgumentParser()
    default_path_database = str(pathlib.Path(__file__).resolve().parent / "database")
    parser.add_argument("--path_database", default=default_path_database)
    parser.add_argument("--num_results", default=12)
    parser.add_argument("--num_cols", default=4)
    parser.add_argument("--caption", default=False)
    args = parser.parse_args()

    logger.info(f"Run with the following parameters: {args}")

    st.markdown(
        """
        <style>
        input {
            font-size: 2rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    column_left, column_right = st.columns([0.95, 0.05])
    with column_left:
        st.header(
            "🕵️‍♂️ SOLA: An Annotation-Free Image Search on the Object Level for Automotive Data Sets"
        )
        with st.expander("README", icon="ℹ️"):
            st.markdown(load_readme())
    with column_right:
        # load FZI logo as SVG
        path = str(pathlib.Path(__file__).parent / "media" / "Logo_FZI.svg")
        with open(path, "rb") as file:
            svg_image = file.read()
        b64 = base64.b64encode(svg_image).decode("utf-8")
        img_tag = f'<img src="data:image/svg+xml;base64,{b64}" width="80"/>'
        st.markdown(img_tag, unsafe_allow_html=True)

    query = st.text_input("Query text")
    labels = ["whole"] + get_labels()
    label = st.pills("Object class", labels, key="label", default="whole")

    data_manager = DataManager(pathlib.Path(args.path_database))
    query_results = data_manager.query(query, label, n=int(args.num_results))

    if len(query_results) == 0:
        st.text("No match in the database.")
    else:
        # show the resulting images in a grid
        num_cols = int(args.num_cols)

        i = 0
        while True:
            with st.container():
                columns = st.columns(num_cols)
                for j in range(num_cols):
                    with columns[j]:
                        query_result = query_results[i]
                        try:
                            if args.caption:
                                st.image(
                                    query_result.image_path,
                                    caption=query_result.image_path,
                                )
                            else:
                                st.image(query_result.image_path)
                        except st.runtime.media_file_storage.MediaFileStorageError as e:
                            error_text = (
                                "Maybe an image was moved or deleted. "
                                "With 'uv run manage_sola.py cleanup' non-existent "
                                "images will be removed from SOLA."
                            )
                            logger.error(error_text)
                            raise Exception(error_text) from e
                    i += 1

                    if i == len(query_results):
                        break
                if i == len(query_results):
                    break
