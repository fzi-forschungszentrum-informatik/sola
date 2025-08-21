# 🕵️‍♂️ SOLA: An Annotation-Free Image Search on the Object Level for Automotive Data Sets


[![IEEE](https://img.shields.io/badge/IEEE-10588869-446F9E.svg?logo=arXiv)](https://ieeexplore.ieee.org/document/10588869)
[![arXiv](https://img.shields.io/badge/arXiv-2312.01860-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2312.01860)

SOLA is an application implemented in Python for searching image data sets in the automotive domain.
The big advantage is that no manual annotations are required for a search.
The user carries out a search query as free text.
It is possible to search specifically for properties of individual objects within the images in the database.
You can find more information about the structure of SOLA in our [papers](#️-citation).


## 🚀 Getting started

For easy execution of SOLA you need the Python package manager [uv](https://docs.astral.sh/uv/).
You can find the installation instructions for uv here: [https://docs.astral.sh/uv/getting-started/installation/](https://docs.astral.sh/uv/getting-started/installation/).

> [!Warning]Note
> If you are using Windows, you must install the [build tools for C++](https://visualstudio.microsoft.com/de/visual-cpp-build-tools/).

After installing uv, clone this repository and execute the following commands in the root folder of the repository.

### 1. Initilize
First you need to add images to SOLA.
You can do this with the following command.
All images in the `<PATH_TO_ADD>` folder and in subfolders are added:
```bash
uv run manage_sola.py add <PATH_TO_ADD>
```

> [!Warning]Note
> The first time `manage_sola.py` is executed, the models are downloaded, so this process may take longer.


> [!TIP]
> If you do not want to search on the object level, you can use the following command. This speeds up the process of adding images enormously.
> ```bash
> uv run manage_sola.py add <PATH_TO_ADD> --no-segmentation
> ```


### 2. Run Streamlit GUI

After adding images to SOLA, you can start searching.
To do this, you can start the user interface with the following command and open it in your browser.
The URL will be shown after startup.
```bash
uv run streamlit run app_sola.py
```

> [!TIP]
> The number of results displayed can be adjusted using the following command.
> For `N` images in the results, execute the following command:
> ```bash
> uv run streamlit run -- app_sola.py --num_results N
> ```

## 🧰 Additional Commands

Retrieve statistics on the data stored in SOLA:
```bash
uv run manage_sola.py stats
```

Check if images in SOLA database still exist and remove non-existent entries:
```bash
uv run manage_sola.py cleanup
```

## ✒️ Citation
We would be pleased if you would cite our publications.

[![IEEE](https://img.shields.io/badge/IEEE-10588869-446F9E.svg?logo=arXiv)](https://ieeexplore.ieee.org/document/10588869)
[![arXiv](https://img.shields.io/badge/arXiv-2312.01860-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2312.01860)

```bibTeX
@inproceedings{rigoll_unveiling_2024,
  title     = {Unveiling Objects with SOLA: An Annotation-Free Image Search on the Object Level for Automotive Data Sets},
  author    = {Rigoll, Philipp and Langner, Jacob and Ries, Lennart and Sax, Eric},
  booktitle = {2024 IEEE Intelligent Vehicles Symposium (IV)},
  year      = {2024},
  month     = {June},
  pages     = {1053--1059},
  publisher = {IEEE},
  location  = {Jeju Island, Korea, Republic of},
  doi       = {10.1109/IV55156.2024.10588869},
  url       = {https://ieeexplore.ieee.org/document/10588869/}
}
```

[![IEEE](https://img.shields.io/badge/IEEE-10422271-446F9E.svg?logo=arXiv)](https://ieeexplore.ieee.org/document/10422271)
[![arXiv](https://img.shields.io/badge/arXiv-2304.10247-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2304.10247)

```bibTeX
@inproceedings{rigoll_focus_2023,
  title     = {Focus on the Challenges: Analysis of a User-friendly Data Search Approach with CLIP in the Automotive Domain},
  author    = {Rigoll, Philipp and Petersen, Patrick and Stage, Hanno and Ries, Lennart and Sax, Eric},
  booktitle = {2023 IEEE 26th International Conference on Intelligent Transportation Systems (ITSC)},
  year      = {2023},
  month     = {September},
  pages     = {168--174},
  publisher = {IEEE},
  location  = {Bilbao, Spain},
  doi       = {10.1109/ITSC57777.2023.10422271},
  url       = {https://ieeexplore.ieee.org/document/10422271/},
}
```


## 📣 Acknowledgments

### just better DATA
The research leading to these results is funded by the German Federal Ministry for Economic Affairs and Climate Action within the project “just better DATA - Effiziente und hochgenaue Datenerzeugung für KI-Anwendungen im Bereich autonomes Fahren". The authors would like to thank the consortium for the successful cooperation.

<a href="https://www.justbetterdata.de/"><img src="./media/Logo_Just_Better_Data.png" height="160" style="padding: 30px;"></a>
<img src="./media/BMWK-EU_Gefördert2023_de_RGB.png" height="210" style="padding: 30px;">


### KI Data Tooling
The research leading to these results is funded by the German Federal Ministry for Economic Affairs and Energy within the project “KI Data Tooling – Methoden und Werkzeuge für das Generieren und Veredeln von Trainings-, Validierungs- und Absicherungsdaten für KI-Funktionen autonomer Fahrzeuge" (19A20001J). The authors would like to thank the consortium for the successful cooperation.

<a href="https://www.ki-datatooling.de/"><img src="./media/Logo_KI_Data_Tooling.png" height="160" style="padding: 30px;"></a>
<img src="./media/Logo_BMWK.png" height="210" style="padding: 30px;">