#!/usr/bin/env bash
# Prépare la machine GPU : environnement (ComfyUI, venv, nœuds, SageAttention 2, huggingface_hub),
# puis les 7 modèles (33 Go, jamais dans l'image) et le démarrage de ComfyUI sur 127.0.0.1:8188.
#
#   IT_ENV_ONLY=1  → environnement seulement (utilisé par le Dockerfile, étage build).
#
# Idempotent : tout ce qui est déjà là est sauté. Aucun secret ici : HF_TOKEN arrive par variable
# d'environnement (repli huggingface_hub seulement) et n'est jamais affiché.
set -euo pipefail

WS="${WORKSPACE:-/workspace}"
COMFY="$WS/ComfyUI"
VENV="$WS/venv"
PY="$VENV/bin/python"
LOGS="$WS/logs"
NOEUDS="$COMFY/custom_nodes"
MODELES="$COMFY/models"
PORT_COMFY=8188

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }

# ---- 1. Environnement -------------------------------------------------------------------------

installer_env() {
  if [ ! -f "$COMFY/main.py" ]; then
    log "ComfyUI : clonage"
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI "$COMFY"
  else
    log "ComfyUI : déjà là"
  fi

  if [ ! -x "$PY" ]; then
    log "venv : création (--system-site-packages : le torch de l'image est réutilisé)"
    python -m venv --system-site-packages "$VENV"
  fi

  # Le torch CUDA 12.8 de l'image ne doit JAMAIS être remplacé par une dépendance d'un nœud.
  local contraintes="$WS/.contraintes-torch.txt"
  "$PY" - > "$contraintes" <<'PYEOF'
import importlib
for nom in ("torch", "torchvision", "torchaudio"):
    try:
        print(f"{nom}=={importlib.import_module(nom).__version__}")
    except ImportError:
        pass
PYEOF
  export PIP_CONSTRAINT="$contraintes"
  export PIP_NO_CACHE_DIR=1

  if [ ! -f "$COMFY/.installe" ]; then
    log "ComfyUI : dépendances"
    "$PY" -m pip install -r "$COMFY/requirements.txt"
    touch "$COMFY/.installe"
  fi

  mkdir -p "$NOEUDS"
  local depot nom
  for depot in kijai/ComfyUI-WanVideoWrapper kijai/ComfyUI-KJNodes Kosinkadink/ComfyUI-VideoHelperSuite Fannovel16/ComfyUI-Frame-Interpolation; do
    nom="${depot#*/}"
    if [ ! -d "$NOEUDS/$nom/.git" ]; then
      log "nœud $nom : clonage"
      git clone --depth 1 "https://github.com/$depot" "$NOEUDS/$nom"
    fi
    if [ ! -f "$NOEUDS/$nom/.installe" ]; then
      log "nœud $nom : dépendances"
      if [ "$nom" = "ComfyUI-Frame-Interpolation" ]; then
        # Installation officielle du nœud (README, Linux) : python install.py.
        (cd "$NOEUDS/$nom" && "$PY" install.py)
      else
        "$PY" -m pip install -r "$NOEUDS/$nom/requirements.txt"
      fi
      touch "$NOEUDS/$nom/.installe"
    fi
  done

  # Les nœuds demandent trois variantes d'OpenCV qui se partagent le même module cv2 et se
  # cassent entre elles : on n'en garde qu'UNE, la plus complète (contrib) sans interface.
  if [ ! -f "$WS/.opencv-unique" ]; then
    log "OpenCV : une seule variante (opencv-contrib-python-headless)"
    "$PY" -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless || true
    "$PY" -m pip install opencv-contrib-python-headless
    touch "$WS/.opencv-unique"
  fi

  if ! "$PY" -c "import sageattention" 2>/dev/null; then
    log "SageAttention 2 : compilation pour l'architecture ${TORCH_CUDA_ARCH_LIST:-12.0} (Blackwell)"
    local src
    src="$(mktemp -d)"
    git clone --depth 1 https://github.com/thu-ml/SageAttention "$src/SageAttention"
    # Sans carte graphique (build Docker), setup.py lit TORCH_CUDA_ARCH_LIST ; 12.0 exige CUDA >= 12.8.
    (cd "$src/SageAttention" && TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}" \
      EXT_PARALLEL="${EXT_PARALLEL:-1}" MAX_JOBS="${MAX_JOBS:-2}" NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:---threads 2}" \
      "$PY" setup.py install)
  else
    log "SageAttention : déjà là"
  fi

  if ! "$PY" -c "import hf_xet, huggingface_hub" 2>/dev/null; then
    log "huggingface_hub : installation"
    "$PY" -m pip install "huggingface_hub[cli,hf_xet]>=0.32"
  fi

  # Jeu de versions TENU, vérifié à CHAQUE démarrage (une image construite avant est remise en ordre) :
  #  - transformers 4.57.6 : MultiTalk (WanVideoWrapper) réécrit le forward de wav2vec2 à l'ancienne ;
  #    avec transformers 5, l'encodeur ne rend plus les couches intermédiaires (hidden_states = None,
  #    « 'NoneType' object is not subscriptable » dans MultiTalkWav2VecEmbeds). Vérifié : 5.27.1 → None,
  #    4.57.6 → 13 couches.
  #  - transformers 4.x exige huggingface-hub < 1.0, or diffusers >= 0.40 exige hub >= 1.23 : sans
  #    tenir diffusers, pip descend hub, diffusers ne s'importe plus et TOUT WanVideoWrapper disparaît
  #    (« Node 'MultiTalkModelLoader' not found »). diffusers 0.39.0 = la dernière qui accepte hub < 1.0
  #    (tout ce que le nœud importe de diffusers y est ; imports vérifiés) ; peft 0.17.1 = le minimum du nœud.
  local voulu="transformers==4.57.6 diffusers==0.39.0 peft==0.17.1" la
  la="$("$PY" -c 'import transformers, diffusers, peft; print(f"transformers=={transformers.__version__} diffusers=={diffusers.__version__} peft=={peft.__version__}")' 2>/dev/null || echo absent)"
  if [ "$la" != "$voulu" ]; then
    log "versions : $la -> $voulu"
    # shellcheck disable=SC2086
    "$PY" -m pip install $voulu "huggingface_hub[cli,hf_xet]>=0.32"
  fi

  "$PY" -c "import sageattention, hf_xet, transformers, diffusers, peft; from diffusers.loaders import PeftAdapterMixin; assert transformers.__version__ == '4.57.6'" \
    && log "environnement prêt ($voulu)"
}

# ---- 2. Modèles -------------------------------------------------------------------------------

# Présent = pas de .aria2 à côté (aria2c réserve la taille finale dès le début) ET au-dessus du plancher.
present() {
  local f="$1" plancher="$2"
  [ -f "$f" ] && [ ! -e "$f.aria2" ] && [ "$(stat -c %s "$f")" -gt "$plancher" ]
}

telecharger() {
  local repo="$1" fichier="$2" dossier="$3" plancher="$4"
  local dest_dir="$MODELES/$dossier" nom
  nom="$(basename "$fichier")"
  local dest="$dest_dir/$nom"
  if present "$dest" "$plancher"; then
    log "modèle $nom : déjà là"
    return 0
  fi
  mkdir -p "$dest_dir"
  # Fichier sans .aria2 mais sous le plancher : il est faux, aria2c repart de zéro.
  local reprise=(-c)
  if [ -f "$dest" ] && [ ! -e "$dest.aria2" ]; then reprise=(); fi

  log "modèle $nom : téléchargement (aria2c)"
  if aria2c -x16 -s16 "${reprise[@]}" --auto-file-renaming=false --allow-overwrite=true \
       --console-log-level=warn --summary-interval=60 \
       -d "$dest_dir" -o "$nom" "https://huggingface.co/$repo/resolve/main/$fichier" \
     && present "$dest" "$plancher"; then
    log "modèle $nom : prêt"
    return 0
  fi

  log "modèle $nom : aria2c a échoué, repli huggingface_hub"
  "$PY" - "$repo" "$fichier" "$dest" <<'PYEOF'
import os, shutil, sys, tempfile
from huggingface_hub import hf_hub_download
repo, fichier, dest = sys.argv[1:4]
for reste in (dest, dest + ".aria2"):
    if os.path.exists(reste):
        os.remove(reste)
with tempfile.TemporaryDirectory(dir=os.path.dirname(dest)) as tmp:
    chemin = hf_hub_download(repo_id=repo, filename=fichier, local_dir=tmp, token=os.environ.get("HF_TOKEN") or None)
    shutil.move(chemin, dest)
PYEOF
  if present "$dest" "$plancher"; then
    log "modèle $nom : prêt (huggingface_hub)"
  else
    log "modèle $nom : ÉCHEC du téléchargement"
    return 1
  fi
}

telecharger_modeles() {
  local Go=$((1024 * 1024 * 1024)) Mo=$((1024 * 1024))
  telecharger Kijai/WanVideo_comfy_fp8_scaled I2V/Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors diffusion_models $((14 * Go))
  telecharger Kijai/WanVideo_comfy_fp8_scaled InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors diffusion_models/InfiniteTalk $((1 * Go))
  telecharger Kijai/wav2vec2_safetensors wav2vec2-chinese-base_fp16.safetensors wav2vec2 $((100 * Mo))
  telecharger Kijai/WanVideo_comfy umt5-xxl-enc-bf16.safetensors text_encoders $((5 * Go))
  telecharger Kijai/WanVideo_comfy Wan2_1_VAE_bf16.safetensors vae $((100 * Mo))
  telecharger Comfy-Org/Wan_2.1_ComfyUI_repackaged split_files/clip_vision/clip_vision_h.safetensors clip_vision $((1 * Go))
  telecharger Kijai/WanVideo_comfy Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors loras $((100 * Mo))
}

# ---- 3. ComfyUI (127.0.0.1 seulement : jamais exposé) ------------------------------------------

comfy_repond() { curl -sf -m 5 "http://127.0.0.1:$PORT_COMFY/system_stats" > /dev/null; }

demarrer_comfy() {
  if comfy_repond; then
    log "ComfyUI : déjà démarré"
    return 0
  fi
  mkdir -p "$LOGS"
  log "ComfyUI : démarrage sur 127.0.0.1:$PORT_COMFY"
  # SEUL ComfyUI part en arrière-plan, détaché de la sortie de ce script (stdin, stdout, stderr
  # redirigés) : sinon il garde ouvert le tube « setup-prod.sh | tee » de boot.sh, qui attend
  # alors pour toujours et le worker ne démarre jamais. (Avant : « cd && nohup … & » mettait
  # toute la liste en arrière-plan, et cette liste gardait le tube ouvert.)
  (cd "$COMFY" || exit 1
   nohup "$PY" main.py --listen 127.0.0.1 --port "$PORT_COMFY" < /dev/null >> "$LOGS/comfyui.log" 2>&1 &
   echo $! > "$LOGS/comfyui.pid")
  local pid attente="${COMFY_ATTENTE_SEC:-600}" i
  pid="$(cat "$LOGS/comfyui.pid")"
  for ((i = 0; i < attente; i += 2)); do
    if comfy_repond; then
      log "ComfyUI : prêt (pid $pid)"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      log "ComfyUI : le processus s'est arrêté (voir comfyui.log)"
      return 1
    fi
    sleep 2
  done
  log "ComfyUI : pas de réponse après ${attente} s"
  return 1
}

installer_env
if [ "${IT_ENV_ONLY:-0}" = "1" ]; then
  log "IT_ENV_ONLY=1 : environnement seulement"
  exit 0
fi
telecharger_modeles
demarrer_comfy

# ---- 4. Nœuds du graphe présents ? Sinon la machine ne prend AUCUN travail (un nœud qui n'a pas
# pu se charger ferait rater chaque vidéo en 2 s et lui coûterait un essai). ----------------------
NOEUDS_GRAPHE=(CLIPVisionLoader GetImageSizeAndCount ImageResizeKJv2 LoadAudio LoadImage MultiTalkModelLoader
  MultiTalkWav2VecEmbeds VHS_VideoCombine WanVideoBlockSwap WanVideoClipVisionEncode WanVideoImageToVideoMultiTalk
  WanVideoLoraSelect WanVideoModelLoader WanVideoPassImagesFromSamples WanVideoSampler WanVideoTextEncodeCached
  WanVideoVAELoader Wav2VecModelLoader "RIFE VFI")
manquants="$(curl -sf -m 30 "http://127.0.0.1:$PORT_COMFY/object_info" | "$PY" -c '
import json, sys
connus = json.load(sys.stdin)
print(", ".join(n for n in sys.argv[1:] if n not in connus))' "${NOEUDS_GRAPHE[@]}" || echo "object_info illisible")"
if [ -n "$manquants" ]; then
  log "nœuds ComfyUI manquants : $manquants (voir comfyui.log)"
  exit 1
fi
log "nœuds ComfyUI : les ${#NOEUDS_GRAPHE[@]} nœuds du graphe sont chargés"
