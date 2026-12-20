"""Interface locale de l'assistant. L'historique reste dans l'onglet."""
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import Assistant, RACINE, K, TAILLE, CHEVAUCHEMENT

app = FastAPI(title="Mémo Python")
assistant = Assistant()
app.mount("/corpus", StaticFiles(directory=RACINE / "corpus"), name="corpus")


class Demande(BaseModel):
    question: str = Field(min_length=2, max_length=400, pattern=r"\S")


@app.get("/")
def accueil():
    return FileResponse(RACINE / "static" / "index.html")


@app.get("/diagnostic")
def diagnostic():
    p = assistant.pages[0]
    return dict(documents=assistant.documents, pages=len(assistant.pages),
                avant=p["brut"][:260], apres=p["texte"][:260],
                morceaux=assistant.morceaux[:2], total=assistant.index.ntotal,
                dimension=assistant.index.d, taille=TAILLE, chevauchement=CHEVAUCHEMENT, k=K)


@app.post("/question")
def question(demande: Demande):
    return assistant.repondre(demande.question.strip())


if __name__ == "__main__":
    print("Ouvrir http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
