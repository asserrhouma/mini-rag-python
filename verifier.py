"""Contrôles sur les PDF et sur les cinq traces d'exécution sauvegardées."""
import json

from rag import RACINE, TAILLE, CHEVAUCHEMENT, REFUS, K, charger, decouper
from evaluer import QUESTIONS


def verifier():
    documents, pages = charger()
    morceaux = decouper(pages)
    print(len(documents), "PDF,", len(pages), "pages,", len(morceaux), "passages")
    assert len(pages) == 37 and len(morceaux) == 208
    assert all(0 < len(m["texte"]) <= TAILLE for m in morceaux)
    for a, b in zip(morceaux, morceaux[1:]):
        if (a["fichier"], a["page"]) == (b["fichier"], b["page"]):
            assert a["fin"] - b["debut"] == CHEVAUCHEMENT
            assert a["texte"][-CHEVAUCHEMENT:] == b["texte"][:CHEVAUCHEMENT]
    for terme in ["Tunis", "Sousse", "billet"]:
        n = sum(p["texte"].lower().count(terme.lower()) for p in pages)
        print(terme, "– occurrences dans le corpus", n)
        assert n == 0
    originaux = {m["id"]: m for m in morceaux}
    tests = json.loads((RACINE / "evaluation/execution.json").read_text(encoding="utf8"))
    assert [t["question"] for t in tests] == QUESTIONS
    for t in tests:
        assert len(t["passages"]) == K
        for p in t["passages"]:
            assert all(p[k] == v for k, v in originaux[p["id"]].items())
        for p in t["sources"]:
            assert p in t["passages"] and p["texte"] in t["prompt"]
    assert tests[-1]["reponse"] == REFUS and tests[-1]["sources"] == []
    print("Découpage, références et refus T5 vérifiés.")


if __name__ == "__main__":
    verifier()
