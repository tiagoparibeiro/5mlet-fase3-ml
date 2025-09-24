import os, zipfile
from kaggle.api.kaggle_api_extended import KaggleApi

DATASET = "hassanabsar/nyc-citi-bike-ride-share-system-data-2023"
OUT_DIR = "data/raw"
os.makedirs(OUT_DIR, exist_ok=True)

api = KaggleApi()
api.authenticate()

api.dataset_download_files(DATASET, path=OUT_DIR, quiet=False, force=True)

for fn in os.listdir(OUT_DIR):
    if fn.endswith(".zip"):
        zp = os.path.join(OUT_DIR, fn)
        with zipfile.ZipFile(zp, "r") as z:
            z.extractall(OUT_DIR)
        os.remove(zp)

print("Arquivos prontos em data/raw/")
