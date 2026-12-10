"""Download the Intel Image Classification dataset via kagglehub and link it to data/intel (needs internet + Kaggle access)."""
import os, shutil, kagglehub
path = kagglehub.dataset_download("puneet6060/intel-image-classification")
print("Downloaded to:", path)
dst = os.path.join(os.path.dirname(__file__), "intel")
if not os.path.exists(dst):
    try: os.symlink(path, dst, target_is_directory=True)
    except OSError: shutil.copytree(path, dst)      # Windows without symlink privilege
print("Dataset available at", dst)
