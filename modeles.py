"""Téléchargement au premier lancement, puis utilisation hors ligne."""
import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

DOSSIER = Path(os.getenv("RAG_MODELS", Path(__file__).parent / "modeles"))
MINILM = "Xenova/paraphrase-multilingual-MiniLM-L12-v2"
QWEN = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
FICHIERS = {
    "tokenizer.json": (MINILM, "tokenizer.json", "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441"),
    "model.onnx": (MINILM, "onnx/model_quantized.onnx", "66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc"),
    "qwen.gguf": (QWEN, "qwen2.5-1.5b-instruct-q4_k_m.gguf", "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e")
}


def preparer():
    DOSSIER.mkdir(exist_ok=True, parents=True)
    for nom, (repo, fichier, empreinte) in FICHIERS.items():
        cible = DOSSIER / nom
        if cible.exists():
            with cible.open("rb") as flux:
                if hashlib.file_digest(flux, "sha256").hexdigest() == empreinte:
                    continue
        print("Téléchargement de", nom, flush=True)
        temp = cible.with_suffix(".part")
        h = hashlib.sha256()
        with urlopen(f"https://huggingface.co/{repo}/resolve/main/{fichier}", timeout=180) as flux, temp.open("wb") as sortie:
            while bloc := flux.read(1024 * 1024):
                h.update(bloc)
                sortie.write(bloc)
        if h.hexdigest() != empreinte:
            raise ValueError(f"Fichier inattendu ou incomplet : {nom}")
        temp.replace(cible)


if __name__ == "__main__":
    preparer()
