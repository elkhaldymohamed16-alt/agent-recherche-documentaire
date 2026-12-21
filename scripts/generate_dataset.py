#!/usr/bin/env python
"""Génère un corpus multi-domaines et un dataset ML multi-échelles (1.2M+)."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.config import charger_config  # noqa: E402
from src.indexer import SearchIndex  # noqa: E402
from src.ingestion import charger_corpus  # noqa: E402
from src.models import FEATURE_NAMES, Passage  # noqa: E402
from src.preprocessing import normaliser_accents, tokeniser  # noqa: E402
from src.ranker import extraire_features_candidats  # noqa: E402

DOMAINES: dict[str, dict[str, list[str]]] = {
    "mlops": {
        "sujets": [
            "le registre de modèles",
            "la surveillance de dérive (data drift)",
            "le pipeline CI/CD machine learning",
            "le versionnage des artefacts",
            "la reproductibilité des expériences",
            "la validation des schémas de données",
            "le déploiement canary en production",
            "la gouvernance des seuils de décision",
            "le monitoring de latence P95",
            "le réentraînement programmé",
        ],
        "outils": [
            "MLflow",
            "DVC",
            "Pytest",
            "GitHub Actions",
            "Prometheus",
            "Grafana",
            "Evidently",
            "Joblib",
            "Scikit-learn",
            "ONNX",
        ],
        "metriques": [
            "PR-AUC",
            "F1-score",
            "ROC-AUC",
            "score de Brier",
            "PSI (Population Stability Index)",
            "taux de faux positifs",
            "latence P95",
            "mémoire RSS",
        ],
        "risques": [
            "la fuite de données entre train et test",
            "la dégradation silencieuse en production",
            "l'absence de traçabilité des hyperparamètres",
            "le stockage de gros binaires .joblib dans Git",
            "un seuil d'abstention non calibré",
        ],
        "regles": [
            "séparer strictement le code, les métadonnées et les poids binaires",
            "geler la graine aléatoire pour garantir des métriques reproductibles",
            "archiver chaque rapport JSON d'entraînement avec son horodatage UTC",
            "bloquer la mise en production si le F1 passe sous le seuil cible",
            "valider les données entrantes avant chaque recalcul d'index",
        ],
    },
    "rag_nlp": {
        "sujets": [
            "le découpage par fenêtre glissante",
            "la pondération TF-IDF et Okapi BM25",
            "la recherche hybride multi-signaux",
            "la réduction sémantique LSA/SVD",
            "l'abstention contrôlée hors corpus",
            "le reranking supervisé de passages",
            "la racinisation légère du français",
            "les n-grammes de caractères",
            "la traçabilité stricte des citations",
            "le filtrage des mots vides français",
        ],
        "outils": [
            "TfidfVectorizer",
            "TruncatedSVD",
            "BM25",
            "HistGradientBoosting",
            "Qdrant",
            "NumPy",
            "SciPy CSR",
            "pypdf",
            "HashingVectorizer",
        ],
        "metriques": [
            "Recall@1",
            "Recall@3",
            "MRR (Mean Reciprocal Rank)",
            "taux d'abstention hors corpus",
            "taux de fausses abstentions",
            "nombre de citations inventées",
            "taux de recouvrement lexical",
        ],
        "risques": [
            "les hallucinations sans passage source vérifié",
            "la perte de contexte aux frontières de sections",
            "le bruit dû aux mots vides non filtrés",
            "la confusion sur les requêtes avec accents manquants",
            "le classement incorrect des passages du même domaine",
        ],
        "regles": [
            "vérifier que chaque citation retournée provient mot pour mot du corpus",
            "renvoyer une abstention explicite quand le score passe sous le seuil",
            "conserver un chevauchement contrôlé entre segments consécutifs",
            "combiner scores lexicaux, n-grammes de caractères et projection latente",
            "mesurer séparément les questions couvertes et hors corpus",
        ],
    },
    "conformite_rgpd": {
        "sujets": [
            "la conformité à la loi 09-08 au Maroc",
            "la déclaration préalable auprès de la CNDP",
            "la minimisation des données personnelles",
            "le registre des traitements internes",
            "la durée de conservation des journaux",
            "le droit d'accès et de rectification",
            "l'anonymisation avant indexation documentaire",
            "le transfert transfrontalier sécurisé",
            "la gestion du consentement explicite",
            "la notification d'incident de sécurité",
        ],
        "outils": [
            "CNDP",
            "RGPD",
            "pseudonymisation SHA-256",
            "chiffrement TLS 1.3",
            "contrôle d'accès RBAC",
            "coffre-fort de secrets",
            "audit logs",
        ],
        "metriques": [
            "délai de réponse réglementaire",
            "couverture d'anonymisation",
            "taux de journaux purgés",
            "taux de requêtes autorisées",
            "pourcentage de champs sensibles masqués",
        ],
        "risques": [
            "l'exposition de données personnelles dans les réponses API",
            "la conservation illimitée des logs de questions utilisateurs",
            "un accès non authentifié aux documents confidentiels",
            "le transfert hors zone sans garanties contractuelles",
            "la présence de mots de passe ou jetons dans les fichiers indexés",
        ],
        "regles": [
            "ne jamais exposer de données personnelles brutes dans les réponses",
            "purger les journaux d'interrogation après la durée légale fixée",
            "masquer automatiquement les numéros d'identité et e-mails sensibles",
            "documenter la finalité et la base légale de chaque corpus ingéré",
            "restreindre l'administration de l'index aux comptes habilités",
        ],
    },
    "fastapi_backend": {
        "sujets": [
            "la validation des schémas Pydantic v2",
            "la gestion centralisée des exceptions HTTP",
            "la limitation de débit (rate limiting)",
            "les sondes de disponibilité /health et /ready",
            "le cycle de vie lifespan de FastAPI",
            "la séparation routes, services et schémas",
            "la pagination et le filtrage des résultats",
            "la journalisation structurée JSON",
            "la configuration par variables d'environnement",
            "les tests d'intégration via TestClient",
        ],
        "outils": [
            "FastAPI",
            "Uvicorn",
            "Pydantic v2",
            "Starlette",
            "Pytest",
            "HTTPX",
            "python-dotenv",
            "Ruff",
            "OpenAPI 3.1",
        ],
        "metriques": [
            "latence médiane P50",
            "latence P95",
            "taux d'erreurs 4xx/5xx",
            "débit requêtes par seconde",
            "couverture de tests unitaires",
        ],
        "risques": [
            "le blocage de la boucle asynchrone par un calcul lourd",
            "des entrées trop longues provoquant un déni de service",
            "le rechargement de l'index à chaque requête entrante",
            "des messages d'erreur révélant les traces internes",
            "l'absence de validation stricte du paramètre top_k",
        ],
        "regles": [
            "charger l'index et les modèles une seule fois au démarrage",
            "limiter la longueur maximale des questions entrantes à 500 caractères",
            "retourner un code HTTP 422 clair sur toute entrée invalide",
            "exposer les métriques de latence et le mode actif dans la réponse",
            "séparer la logique métier du contrôleur HTTP pour faciliter les tests",
        ],
    },
    "docker_devops": {
        "sujets": [
            "le build Docker multi-étapes",
            "l'exécution avec utilisateur non-root",
            "le reverse proxy Nginx et ses en-têtes sécurité",
            "l'orchestration Docker Compose",
            "les vérifications healthcheck automatiques",
            "la gestion des volumes persistants",
            "le pipeline GitHub Actions CI",
            "l'optimisation de la taille des images",
            "la politique de redémarrage restart policy",
            "l'isolation réseau interne des conteneurs",
        ],
        "outils": [
            "Docker",
            "Docker Compose",
            "Nginx",
            "GitHub Actions",
            "python:3.11-slim",
            "Trivy",
            "Hadolint",
            "Make",
        ],
        "metriques": [
            "taille finale de l'image",
            "temps de build CI",
            "temps de démarrage du conteneur",
            "taux de disponibilité",
            "nombre de vulnérabilités critiques",
        ],
        "risques": [
            "exécuter Gunicorn ou Uvicorn avec les droits root",
            "copier le dossier .venv ou .git dans l'image finale",
            "exposer le port backend directement sans proxy frontal",
            "perdre les artefacts générés lors du redémarrage",
            "inclure des secrets en clair dans le Dockerfile",
        ],
        "regles": [
            "utiliser un fichier .dockerignore strict pour accélérer le build",
            "créer un utilisateur système dédié sans privilèges administrateur",
            "configurer un healthcheck interrogeant l'endpoint /health",
            "monter les artefacts entraînés en volume séparé du code source",
            "valider ruff et pytest automatiquement sur chaque push",
        ],
    },
    "data_engineering": {
        "sujets": [
            "la déduplication par empreinte SHA-256",
            "l'ingestion incrémentale de fichiers PDF et Markdown",
            "le partitionnement par shards compressés NPZ",
            "l'entraînement hors mémoire par mini-batches",
            "le contrôle qualité automatisé des passages",
            "la sérialisation compacte float32",
            "la gestion des valeurs manquantes dans les textes",
            "le calcul de statistiques descriptives de corpus",
            "la stratification par groupes sans fuite",
            "le streaming JSONL pour gros volumes",
        ],
        "outils": [
            "NumPy",
            "Pandas",
            "pypdf",
            "SHA-256",
            "NPZ compressé",
            "JSONL streaming",
            "PostgreSQL",
            "Apache Kafka",
            "Spring Batch",
        ],
        "metriques": [
            "taux de doublons éliminés",
            "débit d'ingestion (docs/s)",
            "taux de valeurs manquantes",
            "ratio de compression disque",
            "consommation mémoire maximale",
        ],
        "risques": [
            "la saturation RAM lors du chargement d'un fichier unique géant",
            "des documents PDF corrompus interrompant tout le batch",
            "la présence de passages vides faussant la longueur moyenne BM25",
            "la duplication d'extraits identiques biaisant l'évaluation",
            "des types float64 doublant inutilement le poids sur disque",
        ],
        "regles": [
            "ignorer et journaliser proprement tout fichier illisible sans planter",
            "convertir les matrices de features en float32 avant sauvegarde",
            "découper les datasets au-delà du million de lignes en shards",
            "regrouper les variantes d'un même document avant séparation train/test",
            "publier un manifeste JSON résumant le volume et l'empreinte du corpus",
        ],
    },
}

HORS_CORPUS_QUERIES: list[str] = [
    "Quelle est la meilleure recette traditionnelle du tajine marocain aux olives ?",
    "Combien de temps faut-il cuire un couscous royal à la vapeur ?",
    "Qui a gagné la finale de la Coupe du Monde de football en 2022 ?",
    "Quel temps fera-t-il demain matin à Casablanca et Rabat ?",
    "Comment préparer du thé à la menthe frais avec de la mousse ?",
    "Quelle est la distance moyenne entre la Terre et la planète Mars ?",
    "Comment réparer une fuite d'eau sous l'évier de la cuisine ?",
    "Quels sont les meilleurs hôtels économiques au centre de Marrakech ?",
    "À quelle heure ouvre le musée du Louvre le dimanche à Paris ?",
    "Comment soigner un rhume rapidement avec du miel et du citron ?",
    "Quel est le prix actuel d'un billet d'avion aller-retour vers Madrid ?",
    "Qui a réalisé le film Inception sorti au cinéma en 2010 ?",
    "Comment entretenir un olivier en pot sur un balcon ensoleillé ?",
    "Quelle est la capitale administrative de l'Australie ?",
    "Combien de calories contient une banane mûre de taille moyenne ?",
    "Comment accorder une guitare acoustique sans accordeur électronique ?",
    "Quel joueur de tennis a remporté le plus de titres à Roland-Garros ?",
    "Comment enlever une tache de café sur une chemise blanche en coton ?",
    "Quels vaccins sont recommandés avant un voyage touristique en Thaïlande ?",
    "Comment calculer la surface totale d'un triangle équilatéral ?",
    "Où acheter des chaussures de randonnée imperméables pour l'hiver ?",
    "Quelle est la différence entre un espresso et un cappuccino italien ?",
    "Comment dresser un chiot berger allemand à revenir au rappel ?",
    "Qui a peint le célèbre tableau de la Joconde exposé à Paris ?",
    "Comment faire lever une pâte à pain maison sans levure chimique ?",
    "Quelle est la durée d'un vol direct entre Paris et Montréal ?",
    "Comment changer un pneu crevé sur le bord d'une autoroute ?",
    "Quel roman a remporté le prix Goncourt il y a trois ans ?",
    "Comment réduire le calcaire dans une bouilloire électrique en inox ?",
    "Quelle est la population approximative de la ville de Tokyo ?",
    # Requêtes hors-corpus "piégeuses" partageant des mots génériques français
    "Quel est le rôle d'un arbitre principal dans un match de basket ?",
    "Quels sont les trois principaux ingrédients d'une pizza margherita ?",
    "Quelle est la meilleure architecture pour construire une maison en bois ?",
    "Comment configurer un vélo électrique avant une sortie en montagne ?",
    "Quelle règle doit respecter un conducteur au panneau stop en ville ?",
    "Comment déployer une tente de camping rapide par vent fort ?",
    "Quel est le délai moyen pour obtenir un passeport biométrique ?",
    "Quelle politique de garantie s'applique sur un réfrigérateur neuf ?",
    "Quelles bonnes pratiques adopter pour dormir plus profondément ?",
    "Comment valider une recette de pâtisserie au chocolat sans gluten ?",
    "Quel est le seuil de température pour congeler du poisson frais ?",
    "Comment nettoyer un écran de télévision sans laisser de traces ?",
    "Quelle durée de conservation pour une confiture d'abricot maison ?",
    "Comment organiser un voyage routier de dix jours en Andalousie ?",
    "Quels exercices d'étirement faire après une séance de course à pied ?",
    "Comment calculer les intérêts simples d'un livret d'épargne ?",
    "Quelle est la hauteur exacte de la tour Eiffel avec son antenne ?",
    "Comment préparer une vinaigrette légère à la moutarde et au citron ?",
    "Combien d'os compose le squelette d'un être humain adulte ?",
    "Quel est le meilleur moment de l'année pour visiter l'Islande ?",
]

DOMAIN_HORS_CORPUS: list[str] = [
    "recette de crêpes faciles au lait et aux œufs",
    "résultat du match de ligue des champions hier soir",
    "météo de la semaine prochaine à Tanger",
    "horaires des trains entre Rabat et Fès",
    "conseils pour voyager avec un sac à dos léger",
    "meilleurs films dramatiques coréens à regarder",
    "comment arroser un cactus en intérieur",
    "préparation d'une sauce tomate maison au basilic",
    "prix moyen d'une voiture citadine d'occasion",
    "symptômes de la fatigue après le sport",
    "guide touristique pour trois jours à Lisbonne",
    "quelle architecture pour construire une maison en bois",
    "rôle d'un gardien de but pendant un penalty",
    "règle principale du jeu d'échecs pour débutant",
    "bonnes pratiques pour bien dormir avant un voyage",
]


def generer_corpus_md(
    dossier_sortie: Path,
    docs_par_domaine: int = 20,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Génère un corpus synthétique riche et unique en fichiers Markdown."""
    rng = random.Random(seed)
    if dossier_sortie.exists() and any(dossier_sortie.iterdir()):
        raise FileExistsError("GENERATED_DIR doit être vide")
    dossier_sortie.mkdir(parents=True, exist_ok=True)

    meta_sections: list[dict[str, Any]] = []
    compteur = 0

    for domaine, vocab in DOMAINES.items():
        for i in range(1, docs_par_domaine + 1):
            compteur += 1
            sujet = vocab["sujets"][(i - 1) % len(vocab["sujets"])]
            outil_a = rng.choice(vocab["outils"])
            outil_b = rng.choice([o for o in vocab["outils"] if o != outil_a])
            metrique_a = rng.choice(vocab["metriques"])
            metrique_b = rng.choice([m for m in vocab["metriques"] if m != metrique_a])
            risque = rng.choice(vocab["risques"])
            regle_a = rng.choice(vocab["regles"])
            regle_b = rng.choice([r for r in vocab["regles"] if r != regle_a])
            seuil_val = round(rng.uniform(0.18, 0.88), 2)
            delai_ms = rng.randint(15, 240)
            retention_j = rng.choice([30, 60, 90, 180, 365])
            code_ref = f"{domaine.upper()[:3]}-{compteur:03d}"

            filename = f"{compteur:03d}-{domaine}-{i:02d}.md"
            lignes = [
                f"# Guide {code_ref} : {sujet} ({domaine})",
                "",
                "## Section 1 : Principes et architecture",
                (
                    f"Le dossier {code_ref} traite de {sujet} dans le domaine "
                    f"{domaine}. L'architecture recommandée associe {outil_a} et "
                    f"{outil_b} afin de garantir un traitement stable et vérifiable. "
                    f"La règle fondatrice consiste à {regle_a}."
                ),
                "",
                "## Section 2 : Mise en œuvre technique",
                (
                    f"Pour déployer {sujet} avec {outil_a}, l'équipe applique un "
                    f"paramétrage versionné sous la référence {code_ref}. "
                    f"Le composant {outil_b} complète la chaîne avec une exécution "
                    f"déterministe et une latence cible inférieure à {delai_ms} ms. "
                    f"Il est recommandé de {regle_b}."
                ),
                "",
                "## Section 3 : Métriques et contrôle qualité",
                (
                    f"La performance de {sujet} ({code_ref}) est pilotée à l'aide "
                    f"de {metrique_a} et de {metrique_b}. Le seuil opérationnel "
                    f"de validation est fixé à {seuil_val} sur le jeu de "
                    f"calibration. Tout écart durable déclenche une revue technique "
                    f"avec {outil_a}."
                ),
                "",
                "## Section 4 : Sécurité, gouvernance et risques",
                (
                    f"Le principal risque identifié autour de {sujet} concerne "
                    f"{risque}. Les journaux associés à {code_ref} sont conservés "
                    f"pendant {retention_j} jours maximum puis purgés selon la "
                    f"politique interne. L'accès aux artefacts {outil_b} reste "
                    f"restreint et audité."
                ),
                "",
                "## Section 5 : Bonnes pratiques opérationnelles",
                (
                    f"En exploitation quotidienne pour {code_ref}, il faut "
                    f"contrôler {metrique_a} après chaque mise à jour de "
                    f"{outil_a}. Lorsque {sujet} évolue, l'équipe relance la "
                    f"suite de tests automatisés, met à jour {outil_b} et vérifie "
                    f"le respect du seuil {seuil_val}."
                ),
            ]
            (dossier_sortie / filename).write_text(
                "\n".join(lignes) + "\n", encoding="utf-8"
            )

            meta_sections.append(
                {
                    "source": filename,
                    "domain": domaine,
                    "code_ref": code_ref,
                    "sujet": sujet,
                    "outil_a": outil_a,
                    "outil_b": outil_b,
                    "metrique_a": metrique_a,
                    "metrique_b": metrique_b,
                    "risque": risque,
                    "regle_a": regle_a,
                    "seuil_val": seuil_val,
                    "delai_ms": delai_ms,
                    "retention_j": retention_j,
                }
            )
    return meta_sections


def _generer_eval_etendue(
    meta_docs: list[dict[str, Any]],
    chemin_sortie: Path,
    seed: int = 123,
) -> dict[str, int]:
    """Crée un benchmark équilibré de 60 questions (45 in-corpus + 15 hors)."""
    rng = random.Random(seed)
    questions: list[dict[str, Any]] = []
    qid = 1

    par_domaine: dict[str, list[dict[str, Any]]] = {}
    for doc in meta_docs:
        par_domaine.setdefault(doc["domain"], []).append(doc)

    counts = [8, 8, 8, 7, 7, 7]
    for (domaine, docs), n_pick in zip(sorted(par_domaine.items()), counts):
        rng.shuffle(docs)
        for j, d in enumerate(docs[:n_pick]):
            if j % 3 == 0:
                q_txt = (
                    f"Quel est le seuil opérationnel et la métrique suivie pour "
                    f"{d['sujet']} ({d['code_ref']}) ?"
                )
                q_type = "factuelle"
                sec = "Section 3"
            elif j % 3 == 1:
                q_txt = (
                    f"Quel risque principal menace {d['sujet']} dans le guide "
                    f"{d['code_ref']} et quelle est la durée de conservation ?"
                )
                q_type = "synthese"
                sec = "Section 4"
            else:
                q_txt = (
                    f"Comment mettre en place {d['sujet']} avec {d['outil_a']} "
                    f"et {d['outil_b']} ({d['code_ref']}) ?"
                )
                q_type = "reformulee"
                sec = "Section 2"
            questions.append(
                {
                    "id": qid,
                    "question": q_txt,
                    "source_attendue": d["source"],
                    "section": sec,
                    "type": q_type,
                    "domaine": domaine,
                }
            )
            qid += 1

    hors_pool = list(HORS_CORPUS_QUERIES)
    rng.shuffle(hors_pool)
    for q_txt in hors_pool[:15]:
        questions.append(
            {
                "id": qid,
                "question": q_txt,
                "source_attendue": "",
                "section": "",
                "type": "hors-corpus",
                "domaine": "hors_corpus",
            }
        )
        qid += 1

    chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
    chemin_sortie.write_text(
        json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"total": len(questions), "in_corpus": 45, "hors_corpus": 15}


def _construire_requetes_passage(
    p: Passage,
    meta: dict[str, Any],
    rng: random.Random,
) -> list[str]:
    """Produit des requêtes variées (sans code_ref majoritaire, paraphrases, keywords)."""
    sec = p.section.lower()
    if "section 1" in sec:
        q1 = f"Quels sont les principes de {meta['sujet']} avec {meta['outil_a']} ?"
        q2 = f"architecture {meta['sujet']} {meta['outil_b']}"
        q3 = f"Quelle règle fondatrice pour {meta['sujet']} dans {meta['code_ref']} ?"
    elif "section 2" in sec:
        q1 = f"Comment déployer {meta['sujet']} avec {meta['outil_a']} ?"
        q2 = f"latence cible {meta['delai_ms']} ms {meta['outil_b']}"
        q3 = f"mise en oeuvre technique {meta['sujet']} ({meta['code_ref']})"
    elif "section 3" in sec:
        q1 = f"Quel seuil de validation pour {meta['sujet']} et {meta['metrique_a']} ?"
        q2 = f"métriques {meta['metrique_a']} {meta['metrique_b']}"
        q3 = f"contrôle qualité {meta['sujet']} ({meta['code_ref']})"
    elif "section 4" in sec:
        q1 = f"Quel risque principal concerne {meta['sujet']} ?"
        q2 = (
            f"durée conservation journaux {meta['retention_j']} jours {meta['outil_b']}"
        )
        q3 = f"sécurité gouvernance {meta['risque']}"
    else:
        q1 = f"Quelles bonnes pratiques pour exploiter {meta['sujet']} ?"
        q2 = f"exploitation quotidienne {meta['outil_a']} {meta['metrique_a']}"
        q3 = f"mise à jour {meta['outil_a']} tests {meta['code_ref']}"

    # Variante 4 : mots-clés extraits du texte sans accents (simule un utilisateur presse)
    toks = [t for t in tokeniser(p.texte, retirer_stop_words=True) if len(t) >= 4]
    if len(toks) >= 5:
        q4 = " ".join(rng.sample(toks, k=min(4, len(toks))))
    else:
        q4 = normaliser_accents(q1)
    return [q1, q2, normaliser_accents(q3), q4]


def _extraire_depuis_index(
    index: SearchIndex,
    meta_map: dict[str, dict[str, Any]],
    doc_to_group: dict[str, int],
    hors_queries: list[str],
    group_offset: int,
    rng: random.Random,
    max_passages: int | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    gs: list[np.ndarray] = []
    passages = index.passages
    n_pass = len(passages)
    indices_iter = list(range(n_pass))
    if max_passages is not None and n_pass > max_passages:
        indices_iter = rng.sample(indices_iter, k=max_passages)

    for p_idx in indices_iter:
        passage = passages[p_idx]
        meta = meta_map.get(passage.source)
        if meta is None:
            continue
        groupe = doc_to_group[passage.source]
        queries = _construire_requetes_passage(passage, meta, rng)
        for q in queries:
            q_toks = tokeniser(q, retirer_stop_words=True, appliquer_stem=True)
            tw = index.scores_tfidf_word(q)
            tc = index.scores_tfidf_char(q)
            bm = index.scores_bm25(q_toks)
            ls = index.scores_lsa(q)

            # Hard negatives issus d'AUTRES documents (pour ne pas pénaliser le bon doc)
            combo = 0.45 * tw + 0.30 * bm + 0.15 * tc + 0.10 * ls
            top_indices = np.argsort(combo)[::-1]
            autres_docs = [
                int(i) for i in top_indices if passages[int(i)].source != passage.source
            ]
            hard_negs = autres_docs[:4]
            pool_rand = [
                i
                for i in range(n_pass)
                if passages[i].source != passage.source and i not in hard_negs
            ]
            easy_negs = rng.sample(pool_rand, k=min(2, len(pool_rand)))
            cand_ids = np.array([p_idx, *hard_negs, *easy_negs], dtype=np.int32)

            feats = extraire_features_candidats(
                q, index, tw, tc, bm, ls, q_toks, cand_ids
            )
            labels = np.zeros(len(cand_ids), dtype=np.uint8)
            labels[0] = 1
            groups = np.full(len(cand_ids), groupe, dtype=np.int32)
            xs.append(feats)
            ys.append(labels)
            gs.append(groups)

    for h_idx, q in enumerate(hors_queries):
        for var_i, q_var in enumerate((q, " ".join(q.split()[:6]))):
            q_toks = tokeniser(q_var, retirer_stop_words=True, appliquer_stem=True)
            tw = index.scores_tfidf_word(q_var)
            tc = index.scores_tfidf_char(q_var)
            bm = index.scores_bm25(q_toks)
            ls = index.scores_lsa(q_var)
            combo = 0.40 * tw + 0.30 * bm + 0.30 * tc
            top_indices = np.argsort(combo)[::-1][: min(6, n_pass)].astype(np.int32)
            feats = extraire_features_candidats(
                q_var, index, tw, tc, bm, ls, q_toks, top_indices
            )
            labels = np.zeros(len(top_indices), dtype=np.uint8)
            grp_id = 20_000 + HORS_CORPUS_QUERIES.index(q)
            groups = np.full(len(top_indices), grp_id, dtype=np.int32)
            xs.append(feats)
            ys.append(labels)
            gs.append(groups)

    return xs, ys, gs


def extraire_base_reelle(
    dossier_corpus: Path,
    meta_docs: list[dict[str, Any]],
    seed: int = 42,
    excluded: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extrait des features réelles sur un grand index (720) + 6 mini-index (30)."""
    rng = random.Random(seed)
    cfg = charger_config()
    _, passages, _ = charger_corpus(
        dossier_corpus,
        mode_chunking="section",
        dedupliquer=True,
    )
    excluded = excluded or set()
    passages = [p for p in passages if p.source not in excluded]
    train_out = [q for q in HORS_CORPUS_QUERIES if q not in excluded]
    meta_map = {m["source"]: m for m in meta_docs}
    sources_uniques = sorted({p.source for p in passages})
    doc_to_group = {s: i for i, s in enumerate(sources_uniques)}

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_g: list[np.ndarray] = []

    # Vue 1 : corpus complet (720 passages)
    index_grand = SearchIndex(
        passages=passages,
        utiliser_stop_words=True,
        max_features_word=cfg.max_features_word,
        max_features_char=cfg.max_features_char,
        lsa_components=cfg.lsa_components,
        bm25_k1=cfg.bm25_k1,
        bm25_b=cfg.bm25_b,
    ).build()
    xs, ys, gs = _extraire_depuis_index(
        index_grand,
        meta_map,
        doc_to_group,
        train_out,
        group_offset=20_000,
        rng=rng,
    )
    all_x.extend(xs)
    all_y.extend(ys)
    all_g.extend(gs)

    # Vue 2 : 6 mini-corpus (6 docs = 30 passages) pour généraliser aux petits dossiers
    passages_par_doc: dict[str, list[Passage]] = {}
    for p in passages:
        passages_par_doc.setdefault(p.source, []).append(p)

    for slice_i in range(6):
        sous_docs = rng.sample(sources_uniques, k=min(6, len(sources_uniques)))
        sous_passages = [p for s in sous_docs for p in passages_par_doc[s]]
        mini_index = SearchIndex(
            passages=sous_passages,
            utiliser_stop_words=True,
            max_features_word=cfg.max_features_word,
            max_features_char=cfg.max_features_char,
            lsa_components=cfg.lsa_components,
            bm25_k1=cfg.bm25_k1,
            bm25_b=cfg.bm25_b,
        ).build()
        xs_m, ys_m, gs_m = _extraire_depuis_index(
            mini_index,
            meta_map,
            doc_to_group,
            rng.sample(train_out, k=25),
            group_offset=30_000 + slice_i * 1_000,
            rng=rng,
        )
        all_x.extend(xs_m)
        all_y.extend(ys_m)
        all_g.extend(gs_m)

    return (
        np.vstack(all_x).astype(np.float32),
        np.concatenate(all_y).astype(np.uint8),
        np.concatenate(all_g).astype(np.int32),
    )


def generer_shards_features(
    base_x: np.ndarray,
    base_y: np.ndarray,
    base_g: np.ndarray,
    shards_dir: Path,
    total_rows: int = 1_200_000,
    shard_size: int = 200_000,
    positive_ratio: float = 0.20,
    seed: int = 42,
) -> dict[str, Any]:
    """Étend la base réelle vers 1M+ lignes avec jitter réaliste préservant les zéros."""
    if shards_dir.exists() and any(shards_dir.iterdir()):
        raise FileExistsError("Répertoire de shards non vide")
    shards_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(base_y == 1)
    neg_idx = np.flatnonzero(base_y == 0)
    feat_std = np.maximum(base_x.std(axis=0), 0.005).astype(np.float32)

    ecrites = 0
    pos_total = 0
    shard_num = 0
    taille_disque = 0

    while ecrites < total_rows:
        n = min(shard_size, total_rows - ecrites)
        n_pos = int(round(n * positive_ratio))
        n_neg = n - n_pos

        pick_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        pick_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([pick_pos, pick_neg])
        rng.shuffle(idx)

        x_s = base_x[idx].copy()
        y_s = base_y[idx].copy()
        g_s = base_g[idx].copy()

        # Jitter léger UNIQUEMENT sur les signaux non nuls pour préserver les zéros hors-corpus
        non_zero = x_s > 1e-5
        echelle = rng.uniform(0.95, 1.05, size=(n, 1)).astype(np.float32)
        bruit = rng.normal(0.0, 0.03 * feat_std, size=x_s.shape).astype(np.float32)
        x_aug = np.clip(x_s * echelle + bruit, 0.0, 1.0).astype(np.float32)
        x_s = np.where(non_zero, x_aug, 0.0).astype(np.float32)

        chemin = shards_dir / f"shard_{shard_num:03d}.npz"
        np.savez_compressed(chemin, X=x_s, y=y_s, groups=g_s)
        taille_disque += chemin.stat().st_size
        ecrites += n
        pos_total += int(y_s.sum())
        shard_num += 1

    return {
        "total_rows": ecrites,
        "positive_rows": pos_total,
        "positive_rate": round(pos_total / max(ecrites, 1), 5),
        "num_shards": shard_num,
        "shard_size": shard_size,
        "disk_mb": round(taille_disque / (1024 * 1024), 2),
        "feature_names": list(FEATURE_NAMES),
    }


def generer_domain_jsonl(
    chemin_sortie: Path,
    total_rows: int = 200_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Streame un jeu texte->domaine diversifié (avec bruit réaliste) en JSONL."""
    rng = random.Random(seed)
    chemin_sortie.parent.mkdir(parents=True, exist_ok=True)
    prefixes = [
        "Comment configurer",
        "Expliquez",
        "Quelle est la règle pour",
        "Bonnes pratiques sur",
        "Quel est le risque lié à",
        "Guide pratique :",
        "Procédure pour",
        "Optimisation de",
    ]
    toutes_classes = [*sorted(DOMAINES.keys()), "hors_corpus"]
    counts = {c: 0 for c in toutes_classes}

    with chemin_sortie.open("w", encoding="utf-8") as f:
        for _ in range(total_rows):
            cls = rng.choice(toutes_classes)
            if cls == "hors_corpus":
                base = rng.choice(DOMAIN_HORS_CORPUS)
                extra = rng.choice(
                    ["", " aujourd'hui", " simplement", " à la maison", " en général"]
                )
                texte = f"{base}{extra}"
            else:
                v = DOMAINES[cls]
                pref = rng.choice(prefixes)
                sujet = rng.choice(v["sujets"])
                outil = rng.choice(v["outils"])
                met = rng.choice(v["metriques"])
                mode_fmt = rng.random()
                if mode_fmt < 0.15:
                    texte = f"{outil} {met}"
                elif mode_fmt < 0.35:
                    texte = f"{pref} {sujet}"
                else:
                    texte = f"{pref} {sujet} avec {outil} ({met})"
                if rng.random() < 0.25:
                    texte = normaliser_accents(texte.lower())
            f.write(
                json.dumps({"text": texte, "domain": cls}, ensure_ascii=False) + "\n"
            )
            counts[cls] += 1

    size_mb = round(chemin_sortie.stat().st_size / (1024 * 1024), 2)
    return {
        "total_rows": total_rows,
        "disk_mb": size_mb,
        "class_distribution": counts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Génère le corpus étendu et les datasets ML multi-échelles."
    )
    parser.add_argument("--docs-per-domain", type=int, default=20)
    parser.add_argument("--rows", type=int, default=1_200_000)
    parser.add_argument("--shard-size", type=int, default=200_000)
    parser.add_argument("--domain-rows", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if (
        args.docs_per_domain < 8
        or min(args.rows, args.domain_rows, args.shard_size) < 1
    ):
        parser.error("Minimum 8 documents par domaine et tailles positives")
    t0 = time.perf_counter()
    cfg = charger_config()
    meta_docs = generer_corpus_md(
        cfg.generated_dir, docs_par_domaine=args.docs_per_domain, seed=args.seed
    )
    eval_info = _generer_eval_etendue(
        meta_docs, cfg.training_dir / "eval_extended_questions.json", seed=args.seed
    )
    bench = json.loads(
        (cfg.training_dir / "eval_extended_questions.json").read_text(encoding="utf-8")
    )
    excluded = {q["source_attendue"] or q["question"] for q in bench}
    base_x, base_y, base_g = extraire_base_reelle(
        cfg.generated_dir, meta_docs, seed=args.seed, excluded=excluded
    )
    shards_info = generer_shards_features(
        base_x,
        base_y,
        base_g,
        cfg.training_dir / "shards",
        total_rows=args.rows,
        shard_size=args.shard_size,
        seed=args.seed,
    )
    domain_info = generer_domain_jsonl(
        cfg.training_dir / "domain_queries.jsonl",
        total_rows=args.domain_rows,
        seed=args.seed,
    )

    manifest = {
        "generated_docs": len(meta_docs),
        "excluded_from_reranker": sorted(excluded),
        "base_real_rows": int(len(base_y)),
        "base_positive_rate": round(float(base_y.mean()), 5),
        "eval_extended": eval_info,
        "reranker_dataset": shards_info,
        "domain_dataset": domain_info,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (cfg.training_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
