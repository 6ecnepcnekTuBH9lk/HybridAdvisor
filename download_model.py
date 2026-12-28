import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

from router import MODEL_PATH

URL = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/" + MODEL_PATH.name
DIGEST = "041474553fcabfc2a2d67903f9d2c2e50bd92528e670da4f33b5d0ce6e59fd55"


def verified(path):
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == DIGEST


def download():
    if verified(MODEL_PATH):
        print("Модель уже загружена.")
        return
    MODEL_PATH.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=MODEL_PATH.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        with urlopen(URL, timeout=90) as response, path.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                file.write(chunk)
                print(f"\rПолучено {file.tell() // 1048576} МБ", end="", flush=True)
        if not verified(path):
            raise ValueError("Контрольная сумма файла модели не совпала.")
        os.replace(path, MODEL_PATH)
        print("\nМодель загружена.")
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        download()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Ошибка загрузки модели. {error}")
