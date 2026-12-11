# infinitetalk

Image GPU pour fabriquer les vidéos avatar (InfiniteTalk) de MASSCONTENT : ComfyUI, les nœuds
WanVideoWrapper, KJNodes, VideoHelperSuite et Frame-Interpolation, SageAttention 2 compilée pour les
cartes Blackwell (RTX 5090, RTX PRO : architecture 12.0).

Image : `ghcr.io/davecarrau/infinitetalk-comfy:latest` (reconstruite par GitHub Actions quand le
Dockerfile ou les scripts changent).

**Aucun secret dans ce dépôt ni dans l'image.** Tout arrive par variables d'environnement :

| Variable | Rôle |
|---|---|
| `MASSCONTENT_BASE_URL` | adresse publique du serveur |
| `WORKER_SECRET` | le seul secret de la machine (en-tête `x-pipeline-secret`) |
| `RUNPOD_POD_ID` / `NOVITA_WORKER_NAME` | identifiant de la machine (posé par RunPod / Novita) |
| `IDLE_EXIT_SECONDS` | sans travail depuis ce délai : demande d'arrêt puis sortie (600) |
| `HEARTBEAT_SECONDS` | nouvelles d'une génération en cours (45) |
| `POLL_EMPTY_SECONDS` | attente quand il n'y a pas de travail (10) |
| `HF_TOKEN` | facultatif : jeton Hugging Face pour le repli de téléchargement |

Aucune clé RunPod ni identifiant AWS sur la machine : les fichiers passent par des URL présignées et
l'arrêt est demandé au serveur. Le contrat avec le serveur est décrit en tête de `scripts/worker.py`.

Au démarrage (`scripts/boot.sh`) :
1. un serveur HTTP sur le port **8189** sert uniquement `/workspace/logs` ;
2. `scripts/setup-prod.sh` télécharge les 7 modèles (33 Go, aria2c puis repli huggingface_hub) et
   démarre ComfyUI sur `127.0.0.1:8188` (jamais exposé) ;
3. la boucle du worker (`scripts/worker.py`) prend le relais ; chaque vidéo est fabriquée par
   `scripts/generate.py`. Si ComfyUI ne démarre pas, la machine demande son arrêt au serveur
   (`POST $MASSCONTENT_BASE_URL/api/workers/runpod/terminate`).
