# Branham Cloud Ingestion Worker

Worker d'ingestion cloud du projet **Branham RAG**. Render conserve l'application et le worker d'extraction PDF; les embeddings, la génération et le reranking passent par le gateway Cloudflare Workers AI; Supabase PostgreSQL + pgvector conserve les données et les vecteurs.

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
├── migrations/004_cloudflare_bge_768.sql # Colonne parallèle 768D et RPC dédiée
├── cloudflare/worker/               # Gateway Workers AI + queue d'ingestion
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
   Pour une base existante, inspectez d'abord les tables et exécutez la migration `004_cloudflare_bge_768.sql`. Elle conserve la colonne/vectorisation historique et crée `embedding_768` vide : il faut réindexer avant que la recherche 768D retourne des résultats. N'utilisez pas la migration 003 pour convertir de vieux vecteurs, car un changement de dimension ne re-génère pas les embeddings.
   Le schéma neuf (`schema.sql`) crée :
   - L'extension `vector` (`pgvector`)
   - Les tables `public.sermons` et `public.sermon_paragraphs` (BGE `vector(768)`)
   - La contrainte unique `(sermon_id, page_number, paragraph_number)`
   - L'index HNSW (`vector_cosine_ops`) et l'index sur la clé étrangère `sermon_id`
   - Les politiques RLS (lecture publique `SELECT`, écriture réservée au backend `service_role`)
   - La fonction RPC `public.match_sermon_paragraphs_768(...)` (schéma neuf)

---

## 4. Configuration des secrets

Renseignez `.env` (ne jamais commiter `.env`, et **ne jamais exposer `SUPABASE_SERVICE_ROLE_KEY` côté frontend**) :

```env
SUPABASE_URL=https://votre-projet.supabase.co
SUPABASE_SERVICE_ROLE_KEY=eyJ...
EMBEDDING_PROVIDER=cloudflare
CLOUDFLARE_AI_GATEWAY_URL=https://branham-ai-gateway.<account>.workers.dev
CLOUDFLARE_AI_GATEWAY_SECRET=<same-secret-configured-with-wrangler-secret>
CLOUDFLARE_EMBEDDING_MODEL=@cf/baai/bge-base-en-v1.5
CLOUDFLARE_EMBEDDING_DIMENSION=768
WORKER_CONCURRENCY=2
MAX_RETRIES=3
REQUEST_TIMEOUT=60
BATCH_SIZE=50
TEMP_DIR=/tmp/branham
SOURCE_PERMISSION_CONFIRMED=false
```

> **Protection légale :** Tant que `SOURCE_PERMISSION_CONFIRMED=false`, le worker découvre les sermons mais bloque toute ingestion massive (`permission_required`). Passez à `true` uniquement après validation explicite des droits d'utilisation.

Les autres providers (`gemini`, `local`, `runpod`, `hybrid`) restent configurables. Le gateway exige `GATEWAY_SHARED_SECRET` via `wrangler secret put`; aucun token Cloudflare ne doit être configuré dans Render ou exposé au navigateur. Le modèle de génération par défaut est `@cf/meta/llama-3.3-70b-instruct-fp8-fast` (24k tokens de contexte); mesurez qualité/latence/coût avec vos vrais prompts avant de figer ce choix. Le reranker `@cf/baai/bge-reranker-base` est optionnel et appelé explicitement.

Déploiement Cloudflare : le fichier de configuration à sélectionner est [`branham-cloud-worker/wrangler.toml`](wrangler.toml), avec `main = "cloudflare/worker/src/index.ts"`. Dans Cloudflare, définis **Root directory** sur `branham-cloud-worker`; la commande est alors `npx wrangler deploy`. Si tu lances Wrangler depuis la racine du dépôt H-brain, utilise `npx wrangler deploy --config branham-cloud-worker/wrangler.toml`. La commande nue à la racine du dépôt ne trouve pas la configuration imbriquée et tente de publier un site statique.

Configure `GATEWAY_SHARED_SECRET` et `INGESTION_CALLBACK_SECRET` avec `npx wrangler secret put <NOM> --config ../../wrangler.toml` depuis `cloudflare/worker/`, et `INGESTION_CALLBACK_URL` vers `<URL_RENDER>/ingestion/jobs`. `INGESTION_CALLBACK_SECRET` doit être identique au `WORKER_API_KEY` de Render. Puis lance `npm install && npm run deploy`. La Queue transporte uniquement les métadonnées `job_id`, `sermon_id`, `sermon_code`, `paragraph_ids` et le statut; elle n'accepte pas de PDF. Configure aussi `SUPABASE_URL` et `SUPABASE_SERVICE_ROLE_KEY` sur Render.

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

# 7. Migrer les sermons terminés vers le modèle actif (progressivement)
python -m app.main reindex-completed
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
