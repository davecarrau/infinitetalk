# infinitetalk

Image GPU pour fabriquer les vidéos avatar (InfiniteTalk) de MASSCONTENT : ComfyUI, les nœuds
WanVideoWrapper, KJNodes, VideoHelperSuite et Frame-Interpolation, SageAttention 2 compilée pour les
cartes Blackwell (RTX 5090, RTX PRO : architecture 12.0).

Image : `ghcr.io/davecarrau/infinitetalk-comfy:latest` (reconstruite par GitHub Actions quand le
Dockerfile ou les scripts changent).

**Aucun secret dans ce dépôt ni dans l'image.** Tout arrive par variables d'environnement :

| Variable | Rôle |
|---|---|
| `MASSCONTENT_URL` | adresse du serveur (demande d'arrêt, travail du worker) |
| `GPU_SECRET` | secret partagé avec le serveur (en-tête `x-gpu-secret`) |
| `MACHINE_ID` | identifiant de la machine (repli : `RUNPOD_POD_ID`, `CONTAINER_ID`, nom d'hôte) |
| `HF_TOKEN` | facultatif : jeton Hugging Face pour le repli de téléchargement |

Au démarrage (`scripts/boot.sh`) :
1. un serveur HTTP sur le port **8189** sert uniquement `/workspace/logs` ;
2. `scripts/setup-prod.sh` télécharge les 7 modèles (33 Go, aria2c puis repli huggingface_hub) et
   démarre ComfyUI sur `127.0.0.1:8188` (jamais exposé) ;
3. la boucle du worker (`scripts/worker.py`) prend le relais. Si ComfyUI ne démarre pas, la machine
   demande son arrêt au serveur (`POST $MASSCONTENT_URL/api/gpu/arret`).
