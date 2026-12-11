#!/usr/bin/env bash
# Point d'entrée de la machine GPU.
#   1. Serveur HTTP sur le port 8189 qui sert UNIQUEMENT /workspace/logs (lecture des journaux).
#   2. setup-prod.sh : modèles + ComfyUI sur 127.0.0.1:8188.
#   3. Boucle du worker (scripts/worker.py).
# Si ComfyUI ne démarre pas, la machine demande son arrêt au serveur (elle est payée à la minute).
#
# Variables d'environnement (aucune valeur dans ce dépôt) :
#   MASSCONTENT_BASE_URL  adresse publique du serveur (sans / final)
#   WORKER_SECRET         le seul secret de la machine (en-tête x-pipeline-secret)
#   RUNPOD_POD_ID / NOVITA_WORKER_NAME  identifiant de la machine (repli : nom d'hôte)
#   HF_TOKEN              (facultatif) jeton Hugging Face pour le repli de téléchargement
#   IDLE_EXIT_SECONDS, HEARTBEAT_SECONDS, POLL_EMPTY_SECONDS : réglages du worker (worker.py)
set -uo pipefail

LOGS=/workspace/logs
SCRIPTS="$(cd "$(dirname "$0")" && pwd)"
PY=/workspace/venv/bin/python
mkdir -p "$LOGS"

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOGS/boot.log"; }

machine_id() { echo "${RUNPOD_POD_ID:-${NOVITA_WORKER_NAME:-$(hostname)}}"; }

demander_arret() {
  local raison="$1"
  if [ -z "${MASSCONTENT_BASE_URL:-}" ] || [ -z "${WORKER_SECRET:-}" ]; then
    log "arrêt impossible à demander : MASSCONTENT_BASE_URL ou WORKER_SECRET absent ($raison)"
    return 1
  fi
  local corps
  corps="$("$PY" -c 'import json, sys; print(json.dumps({"machineId": sys.argv[1], "raison": sys.argv[2]}))' "$(machine_id)" "$raison")"
  if curl -sS -m 30 --retry 5 --retry-all-errors -o /dev/null -w "%{http_code}" \
       -X POST "${MASSCONTENT_BASE_URL%/}/api/workers/runpod/terminate" \
       -H "content-type: application/json" -H "x-pipeline-secret: $WORKER_SECRET" \
       --data "$corps" | grep -q '^2'; then
    log "arrêt demandé au serveur ($raison)"
  else
    log "la demande d'arrêt a échoué ($raison)"
  fi
}

# 1. Journaux lisibles de l'extérieur, et rien d'autre.
nohup "$PY" -m http.server 8189 --bind 0.0.0.0 --directory "$LOGS" > /dev/null 2>&1 &
log "journaux servis sur le port 8189 (machine $(machine_id))"

# 2. Modèles et ComfyUI.
if ! bash "$SCRIPTS/setup-prod.sh" 2>&1 | tee -a "$LOGS/setup.log"; then
  log "ComfyUI n'a pas démarré : demande d'arrêt de la machine"
  demander_arret "ComfyUI n'a pas démarré (voir setup.log et comfyui.log)"
  # On reste en vie pour que les journaux restent lisibles jusqu'à l'arrêt.
  sleep infinity
fi

# 3. Boucle du worker : relancé s'il plante ; s'il se termine proprement (code 0), on s'arrête.
if [ ! -f "$SCRIPTS/worker.py" ]; then
  log "scripts/worker.py absent : demande d'arrêt de la machine"
  demander_arret "worker absent de l'image"
  sleep infinity
fi
while true; do
  log "worker : démarrage"
  "$PY" "$SCRIPTS/worker.py" 2>&1 | tee -a "$LOGS/worker.log"
  code="${PIPESTATUS[0]}"
  if [ "$code" -eq 0 ]; then
    log "worker : terminé proprement"
    break
  fi
  log "worker : arrêté avec le code $code, relance dans 10 s"
  sleep 10
done
sleep infinity
