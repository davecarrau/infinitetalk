# Image GPU InfiniteTalk (ComfyUI + WanVideoWrapper + SageAttention 2), cartes Blackwell (sm_120).
# Les modèles (33 Go) n'y sont JAMAIS : setup-prod.sh les télécharge au démarrage de la machine.
# Aucun secret dans l'image : tout arrive par variables d'environnement.

# ---- Étage build : compile et installe tout dans /workspace -------------------------------------
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel AS build

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST=12.0

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY scripts/setup-prod.sh /opt/infinitetalk/scripts/setup-prod.sh
RUN IT_ENV_ONLY=1 bash /opt/infinitetalk/scripts/setup-prod.sh

# Vérification au build : si l'un manque, le build échoue.
RUN /workspace/venv/bin/python -c "import sageattention, hf_xet; print('sageattention et hf_xet : OK')"

# ---- Étage final : l'image légère qui tourne sur la machine GPU ---------------------------------
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# gcc : Triton (utilisé par SageAttention) compile un petit lanceur C au premier appel ;
# sans compilateur, la première vidéo planterait sur la machine.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git ffmpeg aria2 wget curl ca-certificates gcc \
      libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
 && rm -rf /var/lib/apt/lists/*

COPY --from=build /workspace /workspace
COPY scripts/ /opt/infinitetalk/scripts/

# Si une bibliothèque système manque, le build échoue ici au lieu de publier une image cassée.
RUN /workspace/venv/bin/python -c "import cv2, sageattention, hf_xet; print('cv2', cv2.__version__, ': OK')"

# 8189 : journaux en lecture seule (/workspace/logs). ComfyUI (8188) reste sur 127.0.0.1.
EXPOSE 8189
ENTRYPOINT ["bash", "/opt/infinitetalk/scripts/boot.sh"]
