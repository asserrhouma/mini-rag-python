# Mémo Python

Mini-projet RAG · Asser Rhouma · 5e année Génie informatique DS · Groupe 4 · Travail individuel

Cet assistant répond en français à des questions sur les bases de Python, les structures de données et les exceptions. Il recherche des passages dans trois PDF, puis transmet les extraits retenus à un modèle local. Les liens ouvrent la page du PDF à vérifier.

## Installation

Configuration testée sous Linux x86-64 avec Python 3.12, sur CPU. Prévoir une connexion au premier lancement pour les bibliothèques et environ 1,25 Go de modèles. Aucune clé API ni carte graphique à configurer.

Télécharger le ZIP du dépôt et le décompresser, ou utiliser Git.

```bash
git clone https://github.com/asserrhouma/mini-rag-python.git
cd mini-rag-python
```

Dans le dossier qui contient `app.py`, créer un environnement virtuel. Sous Linux, ouvrir un terminal et lancer les commandes suivantes.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Sous Windows x64 avec Python 3.12, utiliser PowerShell. Ces commandes appellent directement le Python de l’environnement.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Le fichier de dépendances ajoute l’index CPU de llama-cpp-python pour installer une version précompilée. Si pip ne trouve pas de version compatible, vérifier la version et l’architecture de Python ainsi que l’accès à cet index.

Attendre le démarrage d’Uvicorn puis ouvrir [http://127.0.0.1:8000](http://127.0.0.1:8000). Au premier lancement, `modeles.py` télécharge les poids et le tokenizer dans `modeles/` et vérifie leurs empreintes SHA-256. En cas de coupure, relancer la même commande. Les lancements suivants fonctionnent hors ligne. L’index est reconstruit au démarrage à partir des PDF inclus.

## Essai dans le navigateur

1. Dans **Assistant**, demander « Quelle méthode ajoute un élément à la fin d’une liste en Python ? » puis cliquer sur **Rechercher**.
2. Ouvrir une référence, par exemple la page 8 de `01-bases.pdf`. Plus bas, comparer les trois passages trouvés au contexte réellement transmis au modèle.
3. Ouvrir **Corpus et index** pour voir les fichiers, le texte avant et après nettoyage, deux passages et les dimensions de l’index.
4. Retrouver une question dans **Historique**. Les échanges restent dans l’onglet pendant la session et peuvent être effacés. Ils ne sont pas ajoutés au prompt suivant.

## Corpus inclus

Les PDF sont des impressions des chapitres du tutoriel français de la Python Software Foundation. La pagination correspond aux fichiers du dépôt. La navigation du site a été retirée. Voir [les conditions de réutilisation](corpus/LICENCE.txt).

| Fichier | Pages | Source |
|---|---:|---|
| [01-bases.pdf](corpus/01-bases.pdf) | 10 | [Introduction informelle à Python](https://docs.python.org/fr/3/tutorial/introduction.html) |
| [02-structures.pdf](corpus/02-structures.pdf) | 14 | [Structures de données](https://docs.python.org/fr/3/tutorial/datastructures.html) |
| [03-exceptions.pdf](corpus/03-exceptions.pdf) | 13 | [Erreurs et exceptions](https://docs.python.org/fr/3/tutorial/errors.html) |

## Où trouver chaque étape

| Étape | Fichier et fonction | Choix |
|---|---|---|
| Chargement et extraction | `rag.py` · `charger` | PyMuPDF lit le texte page par page et conserve le numéro de page. |
| Nettoyage | `rag.py` · `nettoyer` | Les espaces multiples et les retours à la ligne sont regroupés. Les traits d’union conditionnels sont retirés. |
| Découpage | `rag.py` · `decouper` | Fenêtres de 420 caractères au maximum, avec 70 en commun sur une même page. Le code garde la page, le fichier, les positions et un identifiant. |
| Modèles | `modeles.py` · `preparer` | [MiniLM multilingue](https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2) en ONNX quantifié pour le français et [Qwen2.5 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) en Q4_K_M pour la génération locale sur CPU. |
| Vectorisation | `rag.py` · `Encodeur.encoder` | Moyenne des vecteurs des tokens utiles, puis normalisation L2. Mêmes opérations pour les questions. |
| Stockage | `rag.py` · `indexer` | FAISS IndexFlatIP effectue une recherche exacte sur les 208 vecteurs de dimension 384. Les fichiers générés sont `index/python.faiss` et `index/passages.json`. |
| Recherche | `rag.py` · `Assistant.rechercher`, `mots` | Le score combine 60 % de similarité cosinus et 40 % de couverture des termes de la question par préfixes. Le Top-3 réserve une place à chaque partie si un « et » sépare deux segments assez longs. |
| Contexte | `rag.py` · `Assistant.repondre`, `construire_prompt` | Seuls les passages dont le score atteint max(0,32, meilleur score − 0,14) sont fournis au LLM avec la question. |
| Réponse | `rag.py` · `Assistant.repondre` | Qwen répond à température 0. Si aucun extrait ne passe le seuil, si la réponse est vide ou tronquée ou si elle contient ABSENT, l’application refuse et ne cite rien. |
| Interface | `app.py` · `accueil`, `question`, `diagnostic` et `static/index.html` · `render`, `chunks`, `historyList` | FastAPI sépare la recherche de l’affichage. Le navigateur gère les liens et l’historique de session. |

## Reproduire les cinq tests

Les [sorties enregistrées](evaluation/execution.json) contiennent les questions, les passages, les scores, le contexte, les réponses et les références. Pour les vérifier puis les régénérer, arrêter le serveur avec Ctrl+C et utiliser le même environnement Python. Sous Windows, remplacer `python` par `.\.venv\Scripts\python.exe` si nécessaire.

```bash
python verifier.py
python evaluer.py
python verifier.py
```

`evaluer.py` remplace `evaluation/execution.json` par une nouvelle exécution. La formulation peut varier selon la machine. `verifier.py` contrôle le découpage, la correspondance des passages avec les PDF et le refus T5. La pertinence se juge en lisant les passages.

| Cas | Attendu et point de contrôle |
|---|---|
| T1 – explicite | Ajouter un élément avec append, document 01 p. 8. |
| T2 – explicite | Utiliser `**` pour la puissance, document 01 p. 2. |
| T3 – deux passages | Retrouver append (02 p. 1) et % (01 p. 2). La réponse enregistrée juxtapose les deux. |
| T4 – reformulation | Retrouver append. C088 décrit le dépaquetage et apporte peu à la réponse. |
| T5 – hors corpus | Refuser le tarif ferroviaire. Les trois PDF ne contiennent ni Tunis, ni Sousse, ni billet. |

Les références affichées correspondent aux extraits transmis au modèle. Un extrait peut être peu utile, et un score élevé ne garantit pas la réponse. Pour un exemple de code, vérifier l’indentation dans le PDF car le nettoyage aplatit les lignes.
