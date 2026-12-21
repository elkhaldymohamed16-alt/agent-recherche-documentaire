# Agent de recherche documentaire (Projet N°1 — Catalogue)

**Module :** Développement et déploiement d'applications intelligentes (EMSI Casablanca — 5IAD G3)
**Sujet du catalogue :** N°1 — Agent de recherche documentaire (Catégorie : Connaissance et RAG)
**Binôme :**
- **Mohammed Amine Elkhaldy** (`@elkhaldymohamed16-alt`) — Architecture, moteur RAG, API et intégration
- **Aymen Elhaimer** (`@aymen-elhaimer`) — Données, ingestion, évaluation, tests et conteneurisation

## Objectif

Interroger en langage naturel un corpus de documents techniques et réglementaires (PDF texte et Markdown) et obtenir en moins de 10 secondes une réponse sourcée avec citations exactes (fichier, section/page) et mécanisme d'abstention lorsque la question sort du corpus.

## Lancer la version 2

Depuis la racine avec Docker et Compose v2, exécuter les commandes suivantes.

```bash
docker compose up --build --wait --wait-timeout 150
python3 scripts/check_http.py http://127.0.0.1:8080
```

Ouvrir [Atlas](http://127.0.0.1:8080) ou [Swagger](http://127.0.0.1:8080/docs).
Pour arrêter les deux services, exécuter `docker compose down`.
Le premier build entraîne les modèles sur CPU, construit l'index de référence, évalue les moteurs et lance Ruff et pytest. Les couches Docker réutilisent ensuite les résultats. Les modèles, données générées et rapports restent dans l'image, indépendamment des anciens dossiers locaux. Pour exporter les rapports, utiliser un dossier neuf.

```bash
dest=$(mktemp -d)
docker compose cp api:/app/artifacts/. "$dest/"
echo "$dest"
```

## Recherche et architecture

Nginx sert les fichiers statiques et relaie les appels à FastAPI. L'API construit en mémoire un index par corpus au démarrage pour éviter de servir un index périmé. Elle renvoie un extrait exact avec son document, sa section, les scores et le temps de recherche. Le classifieur de domaine fournit une indication et ne filtre pas les passages. Aucun LLM externe n'est requis.

```bash
curl -s http://127.0.0.1:8080/ask -H 'Content-Type: application/json' \
  -d '{"question":"Quelle autorité supervise la loi 09-08 au Maroc ?","corpus":"sample","mode":"hybrid","top_k":3}'
```

- `GET /health` et `GET /metrics` acceptent `?corpus=sample` ou `?corpus=extended`.
- `POST /ask` accepte de 1 à 500 caractères et de 1 à 5 passages. Les modes sont `tfidf` (défaut), `bm25`, `lsa`, `hybrid` et `ml`.
- Le mode hybride conserve le seuil lexical puis renforce les passages admissibles avec le reranker, BM25 et LSA. Son score de classement peut dépasser 1. Le mode ml applique séparément le seuil calibré sur les paires. Aucun score ne garantit une réponse exacte.
- Le corpus de référence comporte 3 Markdown et 2 PDF. Le corpus étendu comprend 120 guides synthétiques répartis en 6 domaines. Les guides synthétiques servent à l'expérimentation.

## Protocole et limites

Les scripts génèrent 1 200 000 paires augmentées par rééchantillonnage et bruit, ainsi que 200 000 exemples pour le classifieur de domaine. Le reranker compare trois estimateurs et calibre le seuil sur un groupe séparé. Ses données excluent les 45 guides ciblés et les 15 questions négatives du benchmark étendu. Les variantes d'une question négative restent dans le même groupe. Le classifieur sépare les textes normalisés par hachage. Des formulations et thèmes proches subsistent. Les statistiques sur paires augmentées ne mesurent pas la qualité de bout en bout.

Les 20 questions initiales incluent une seule question hors corpus. Les 60 questions étendues comprennent 45 questions avec identifiant du guide, ce qui facilite le classement. R@k mesure une correspondance de fichier parmi les k premiers passages, Complet@3 vérifie tous les fichiers attendus et MRR@3 le rang du premier fichier pertinent. Ces indicateurs ne vérifient pas la justesse de la section. Pour étudier la généralisation, prévoir des questions indépendantes sans référence explicite.

## Développement local sur Python 3.12

Travailler dans une copie propre. Le générateur refuse les dossiers de sortie non vides. Conserver les anciens artefacts à part. Utiliser uniquement les modèles produits par le projet.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/generate_dataset.py
python scripts/train_model.py
python scripts/build_index.py
python scripts/evaluate.py
ruff check src api scripts tests
python -m pytest -q
python -m uvicorn api.main:app
```

Les documents de la première semaine dans `docs/` décrivent le cadrage historique. La version actuelle utilise HTML, CSS et JavaScript avec FastAPI et Nginx.
