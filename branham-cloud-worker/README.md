# Branham Cloud Ingestion Worker

Moteur d'ingestion cloud autonome pour le projet **Branham RAG**.  
Découvre les sermons depuis le catalogue officiel Voice of God Recordings (`branham.org`), télécharge les PDF par streaming HTTPS dans des fichiers temporaires éphémères, extrait chaque paragraphe avec PyMuPDF, génère des embeddings 384 dimensions (`sentence-transformers/all-MiniLM-L6-v2`) et les enregistre dans **Supabase PostgreSQL + pgvector**.

---

## 1. Architecture

```
branham-cloud-worker/
├── app/
│   ├── main.py                     # CLI (discover, status, ingest, retry-failed, reindex)
│   ├── config.py                   # Configuration Pydantic via .env
│   ├── discovery/                  # Exploration catalogue + validation domaine/droits
│   ├── fetcher/                    # Streaming HTTPS, signature %PDF-, backoff, cleanup
│   ├── processing/                 # PyMuPDF, nettoyage paragraphes, SentenceTransformers
│   ├── database/                   # Client Supabase & repositories idempotents
│   ├── orchestrator/               # File d'attente, reprise, retries, concurrence
│   └── monitoring/                 # Logs JSON structurés & métriques
├── migrations/schema.sql           # Tables, index HNSW, RLS et RPC match_sermon_paragraphs
└── tests/                          # Suite pytest complète (PDF synthétiques & mocks)
```

---

## 2. Installation locale

Prérequis : **Python 3.11+**.

```bash
cd branham-cloud-worker
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

---

## 3. Configuration Supabase & Migrations SQL

1. Créez un projet Supabase.
2. Ouvrez **SQL Editor** dans le dashboard Supabase (ou utilisez `psql`) et exécutez le fichier [`migrations/schema.sql`](migrations/schema.sql).
   Cela crée :
   - L'extension `vector` (`pgvector`)
   - Les tables `public.sermons` et `public.sermon_paragraphs` (`vector(384)`)
   - La contrainte unique `(sermon_id, page_number, paragraph_number)`
   - L'index HNSW (`vector_cosine_ops`) et l'index sur la clé étrangère `sermon_id`
   - Les politiques RLS (lecture publique `SELECT`, écriture réservée au backend `service_role`)
   - La fonction RPC `public.match_sermon_paragraphs(...)`

---

## 4. Configuration des secrets

Renseignez `.env` (ne jamais commiter `.env`, et **ne jamais exposer `SUPABASE_SERVICE_ROLE_KEY` côté frontend**) :

```env
SUPABASE_URL=https://votre-projet.supabase.co
SUPABASE_SERVICE_ROLE_KEY=eyJ...
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384
WORKER_CONCURRENCY=2
MAX_RETRIES=3
REQUEST_TIMEOUT=60
BATCH_SIZE=50
TEMP_DIR=/tmp/branham
SOURCE_PERMISSION_CONFIRMED=false
```

> **Protection légale :** Tant que `SOURCE_PERMISSION_CONFIRMED=false`, le worker découvre les sermons mais bloque toute ingestion massive (`permission_required`). Passez à `true` uniquement après validation explicite des droits d'utilisation.

---

## 5. Utilisation CLI & Première ingestion

```bash
# 1. Découvrir les sermons du catalogue officiel
python -m app.main discover

# 2. Consulter l'état du pipeline
python -m app.main status

# 3. Tester l'ingestion sur 5 sermons autorisés
python -m app.main ingest --limit 5

# 4. Ingérer tous les sermons en attente (et reprendre les traitements interrompus)
python -m app.main ingest --all

# 5. Relancer les sermons en échec (sous MAX_RETRIES)
python -m app.main retry-failed

# 6. Réindexer un sermon précis
python -m app.main reindex --sermon-code 63-0120M
```

---

## 6. Déploiement Cloud (Render / Railway)

Le projet inclut un `Dockerfile` prêt pour un Background Worker sans interface graphique :

- **Render** : Créez un service *Background Worker* pointant sur `branham-cloud-worker/Dockerfile`, configurez les variables d'environnement secrètes dans le dashboard Render, puis définissez la commande de démarrage (ex. `ingest --all`).
- **Railway** : Déployez depuis le dossier `branham-cloud-worker` avec le `Dockerfile` détecté automatiquement, ajoutez les variables d'environnement, et lancez les commandes CLI ou un cron job.
- **Docker Compose local** :
  ```bash
  docker compose build
  docker compose run --rm branham-worker discover
  docker compose run --rm branham-worker status
  ```

---

## 7. Monitoring & Maintenance

- **Logs** : Sortie JSON structurée sur `stdout` (`timestamp`, `level`, `logger`, `message`, contexte).
- **Métriques** : `python -m app.main status` retourne en JSON le nombre de sermons par statut (`discovered`, `pending`, `processing`, `completed`, `failed`, `requires_ocr`, `permission_required`), total de pages, total de paragraphes, temps moyen de traitement et dernière erreur.
- **Reprise après crash** : Les sermons restés en statut `processing` sont automatiquement repris au prochain `ingest`.
- **Tests** :
  ```bash
  pytest -v
  ```
