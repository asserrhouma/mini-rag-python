"""Cinq questions exécutées sur le même pipeline que l'interface."""
import json
from rag import Assistant, RACINE

QUESTIONS = [
    "Quelle méthode ajoute un élément à la fin d’une liste en Python ?",
    "Quel opérateur permet de calculer une puissance en Python ?",
    "Quelle méthode ajoute un élément à la fin d’une liste et quel opérateur donne le reste d’une division entière ?",
    "Comment rajouter une valeur en fin de liste ?",
    "Quel est le prix d’un billet de train entre Tunis et Sousse ?",
]

if __name__ == "__main__":
    assistant = Assistant()
    print(len(assistant.pages), "pages,", assistant.index.ntotal, "passages")
    sorties = []
    for i, question in enumerate(QUESTIONS, 1):
        resultat = assistant.repondre(question)
        sorties.append(resultat)
        print(i, resultat["reponse"], [(p["id"],p["score"]) for p in resultat["passages"]], flush=True)
    dossier = RACINE / "evaluation"
    dossier.mkdir(exist_ok=True)
    (dossier / "execution.json").write_text(json.dumps(sorties, ensure_ascii=False, indent=2), encoding="utf8")
