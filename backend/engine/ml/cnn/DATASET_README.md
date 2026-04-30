"""
CASIA 2.0 Dataset Download and Setup Instructions
==================================================

The CASIA 2.0 dataset is required for training the CNN model.

DOWNLOAD:
---------
1. Register at http://www.forensics.idm.pi.tum.de/casia2
2. Download CASIA 2.0 Revised dataset (~7 GB)

DIRECTORY STRUCTURE:
-------------------
Place the dataset at:

    backend/dataset/CASIA2.0_revised/

Expected structure:

    backend/dataset/CASIA2.0_revised/
    ├── Au/          (Authentic images ~7000 files)
    │   ├── Au_ani_00001.jpg
    │   ├── Au_ani_00002.jpg
    │   └── ...
    ├── Tp/          (Tampered images ~7000 files)
    │   ├── Tp_D_CNN_00001.jpg
    │   ├── Tp_D_CNN_00002.jpg
    │   └── ...
    ├── au_list.txt  (optional, list of authentic filenames)
    └── tp_list.txt  (optional, list of tampered filenames)

VERIFICATION:
------------
After placing the dataset, run:

    python backend/engine/ml/cnn/train.py

The script will automatically detect the images in Au/ and Tp/ folders.

SUPPORTED FORMATS:
-----------------
- .jpg / .jpeg (primary format)
- .png
- .bmp
- .tiff

IMPORTANT NOTE:
--------------
The CASIA 2.0 dataset is copyrighted academic content.
Ensure you have proper authorization to use it for your research.
