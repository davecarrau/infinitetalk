#!/usr/bin/env python3
"""Fabrique UNE vidéo InfiniteTalk (une image + une voix -> un MP4) avec ComfyUI (127.0.0.1:8188).

Graphe repris de l'exemple officiel de ComfyUI-WanVideoWrapper
(example_workflows/wanvideo_2_1_14B_I2V_InfiniteTalk_example_03.json), entrées des nœuds lues dans
leur code (nodes_model_loading.py, nodes.py, multitalk/nodes.py, nodes_sampler.py), sans séparation
de voix (la voix de synthèse est déjà propre). Points d'accès ComfyUI lus dans server.py :
POST /prompt, GET /history/{prompt_id}, POST /interrupt.

Réglages FIXES : Wan2.1 I2V 14B 720p fp8 scaled + InfiniteTalk Single, LoRA lightx2v, 4 étapes
(moins casse la synchronisation des lèvres), euler, shift 3, audio_scale 1.0, sageattn sur
Blackwell (sdpa ailleurs ; jamais SageAttention 3 ni torch.compile), blockswap 10 (20 sur 24 Go),
colormatch mkl.

Fenêtres : 81 images, chacune reprend les 9 dernières de la précédente -> 81 + 72k images à 25/s.
L'audio est complété de silence jusqu'à la fin de la dernière fenêtre (sinon les lèvres décrochent).

Journal (lu par worker.py) : « gen PROGRESSION images=<faites>/<total> » toutes les 30 s,
« gen DONE in Xs -> <chemin> » à la fin. Codes de sortie : 0 fait, 1 échec, 3 mémoire insuffisante.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

COMFY_URL = "http://127.0.0.1:8188"
WORKSPACE = Path(os.environ.get("WORKSPACE", "/workspace"))
COMFY_DIR = WORKSPACE / "ComfyUI"
COMFY_LOG = WORKSPACE / "logs" / "comfyui.log"
SETUP = Path(__file__).resolve().parent / "setup-prod.sh"

FPS = 25
FENETRE = 81
REPRISE = 9  # motion_frame : images reprises de la fenêtre précédente
PAS = FENETRE - REPRISE  # 72 images nouvelles par fenêtre
ATTENTE_COMFY_SEC = 5400  # < 7 200 s du worker, qui tue le sous-processus au-delà
PROGRESSION_SEC = 30

GIO = 1024**3
# Plancher physique : modèles déchargés en mémoire vive (14B fp8 + InfiniteTalk + blocs échangés)
# et carte graphique minimale pour le 14B en fp8 avec échange de blocs.
PLANCHER_RAM = 24 * GIO
PLANCHER_VRAM = 20 * GIO
MARGE = 1.6

PROMPT = "a person calmly speaking to the camera, talking naturally to a friend, realistic, highly detailed face, sharp"
NEGATIF = (
    "bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards"
)


def log(message: str) -> None:
    print(message, flush=True)


# ---- Calculs purs (testés) -------------------------------------------------------------------


def images_alignees(duree_audio_sec: float) -> int:
    """Nombre d'images aligné sur une fin de fenêtre : 81 + 72k, au moins la durée de l'audio."""
    n = max(1, math.ceil(round(duree_audio_sec * FPS, 6)))
    if n <= FENETRE:
        return FENETRE
    return FENETRE + PAS * math.ceil((n - FENETRE) / PAS)


def nombre_fenetres(total: int) -> int:
    return 1 + (total - FENETRE) // PAS


def images_faites(fenetres_commencees: int, total: int) -> int:
    """Images terminées quand la fenêtre n° `fenetres_commencees` vient de commencer."""
    finies = fenetres_commencees - 1
    if finies <= 0:
        return 0
    return min(total, FENETRE + PAS * (finies - 1))


def octets_images(total: int, largeur: int, hauteur: int) -> int:
    """Images du travail en mémoire (float32, 3 canaux), comme ComfyUI les garde."""
    return total * largeur * hauteur * 3 * 4


def plancher_ram(total: int, largeur: int, hauteur: int) -> int:
    return PLANCHER_RAM + int(octets_images(total, largeur, hauteur) * MARGE)


def interpolation_possible(ram_libre: int, total: int, largeur: int, hauteur: int) -> bool:
    """RIFE x2 seulement si la mémoire libre couvre 3 fois les images du travail, marge 1,6."""
    return ram_libre >= 3 * octets_images(total, largeur, hauteur) * MARGE


def blocs_a_echanger(vram_totale: int) -> int:
    return 20 if vram_totale <= 25 * GIO else 10


def attention(capacite_majeure: int) -> str:
    return "sageattn" if capacite_majeure == 12 else "sdpa"


# ---- Machine ---------------------------------------------------------------------------------


@dataclass
class Memoire:
    ram_libre: int
    vram_totale: int
    capacite_majeure: int


def lire_memoire() -> Memoire:
    ram = 0
    with open("/proc/meminfo", encoding="utf-8") as f:
        for ligne in f:
            if ligne.startswith("MemAvailable:"):
                ram = int(ligne.split()[1]) * 1024
    sortie = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total,compute_cap", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=8, check=True,
    ).stdout.strip().splitlines()[0]
    vram_mio, cap = [x.strip() for x in sortie.split(",")]
    return Memoire(ram_libre=ram, vram_totale=int(float(vram_mio)) * 1024 * 1024, capacite_majeure=int(cap.split(".")[0]))


def duree_media(chemin: Path) -> float:
    sortie = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(chemin)],
        capture_output=True, text=True, timeout=60, check=True,
    ).stdout.strip()
    return float(sortie)


def completer_audio(source: Path, dest: Path, total: int) -> None:
    """Audio complété de silence jusqu'à la fin exacte de la dernière fenêtre."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(source), "-af", f"apad=whole_dur={total / FPS:.4f}",
         "-t", f"{total / FPS:.4f}", "-ac", "1", "-ar", "16000", str(dest)],
        check=True, timeout=300,
    )


# ---- Graphe ComfyUI --------------------------------------------------------------------------


def graphe(image: str, audio: str, total: int, largeur: int, hauteur: int, prefixe: str,
           blocs: int, mode_attention: str, rife: bool) -> dict:
    g: dict = {
        "1": {"class_type": "MultiTalkModelLoader",
              "inputs": {"model": "InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors"}},
        "2": {"class_type": "WanVideoBlockSwap",
              "inputs": {"blocks_to_swap": blocs, "offload_img_emb": False, "offload_txt_emb": False,
                         "use_non_blocking": True, "vace_blocks_to_swap": 0, "prefetch_blocks": 1,
                         "block_swap_debug": False}},
        "3": {"class_type": "WanVideoLoraSelect",
              "inputs": {"lora": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors", "strength": 1.0,
                         "low_mem_load": False, "merge_loras": False}},
        "4": {"class_type": "WanVideoModelLoader",
              "inputs": {"model": "Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors", "base_precision": "bf16",
                         "quantization": "fp8_e4m3fn_scaled", "load_device": "offload_device",
                         "attention_mode": mode_attention, "block_swap_args": ["2", 0], "lora": ["3", 0],
                         "multitalk_model": ["1", 0]}},
        "5": {"class_type": "WanVideoVAELoader", "inputs": {"model_name": "Wan2_1_VAE_bf16.safetensors", "precision": "bf16"}},
        "6": {"class_type": "WanVideoTextEncodeCached",
              "inputs": {"model_name": "umt5-xxl-enc-bf16.safetensors", "precision": "bf16", "positive_prompt": PROMPT,
                         "negative_prompt": NEGATIF, "quantization": "disabled", "use_disk_cache": True, "device": "gpu"}},
        "7": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "8": {"class_type": "LoadImage", "inputs": {"image": image}},
        "9": {"class_type": "ImageResizeKJv2",
              "inputs": {"image": ["8", 0], "width": largeur, "height": hauteur, "upscale_method": "lanczos",
                         "keep_proportion": "crop", "pad_color": "0, 0, 0", "crop_position": "center",
                         "divisible_by": 16, "device": "cpu"}},
        "10": {"class_type": "GetImageSizeAndCount", "inputs": {"image": ["9", 0]}},
        "11": {"class_type": "WanVideoClipVisionEncode",
               "inputs": {"clip_vision": ["7", 0], "image_1": ["10", 0], "strength_1": 1.0, "strength_2": 1.0,
                          "crop": "center", "combine_embeds": "average", "force_offload": True, "tiles": 0, "ratio": 0.5}},
        "12": {"class_type": "LoadAudio", "inputs": {"audio": audio}},
        "13": {"class_type": "Wav2VecModelLoader",
               "inputs": {"model": "wav2vec2-chinese-base_fp16.safetensors", "base_precision": "fp16", "load_device": "main_device"}},
        "14": {"class_type": "MultiTalkWav2VecEmbeds",
               "inputs": {"wav2vec_model": ["13", 0], "audio_1": ["12", 0], "normalize_loudness": True, "num_frames": total,
                          "fps": float(FPS), "audio_scale": 1.0, "audio_cfg_scale": 1.0, "multi_audio_type": "para"}},
        "15": {"class_type": "WanVideoImageToVideoMultiTalk",
               "inputs": {"vae": ["5", 0], "width": ["10", 1], "height": ["10", 2], "frame_window_size": FENETRE,
                          "motion_frame": REPRISE, "force_offload": False, "colormatch": "mkl", "start_image": ["10", 0],
                          "tiled_vae": False, "clip_embeds": ["11", 0], "mode": "infinitetalk", "output_path": ""}},
        "16": {"class_type": "WanVideoSampler",
               "inputs": {"model": ["4", 0], "image_embeds": ["15", 0], "text_embeds": ["6", 0], "multitalk_embeds": ["14", 0],
                          "steps": 4, "cfg": 1.0, "shift": 3.0, "seed": 42, "force_offload": True, "scheduler": "euler",
                          "riflex_freq_index": 0}},
        "17": {"class_type": "WanVideoPassImagesFromSamples", "inputs": {"samples": ["16", 0]}},
    }
    images = ["17", 0]
    if rife:
        g["18"] = {"class_type": "RIFE VFI",
                   "inputs": {"ckpt_name": "rife49.pth", "frames": ["17", 0], "clear_cache_after_n_frames": 10,
                              "multiplier": 2, "fast_mode": True, "ensemble": True, "scale_factor": 1.0,
                              "dtype": "float32", "torch_compile": False, "batch_size": 1}}
        images = ["18", 0]
    g["19"] = {"class_type": "VHS_VideoCombine",
               "inputs": {"images": images, "frame_rate": FPS * 2 if rife else FPS, "loop_count": 0,
                          "filename_prefix": prefixe, "format": "video/h264-mp4", "pingpong": False,
                          "save_output": True, "audio": ["12", 0], "pix_fmt": "yuv420p", "crf": 19,
                          "save_metadata": False, "trim_to_audio": False}}
    return g


# ---- Dialogue avec ComfyUI -------------------------------------------------------------------


class MoteurTombe(Exception):
    """ComfyUI ne répond plus (processus mort ou bloqué) ; `fenetres` = fenêtres commencées."""

    def __init__(self, fenetres: int):
        super().__init__(f"ComfyUI ne répond plus ({fenetres} fenêtres commencées)")
        self.fenetres = fenetres


class ErreurNoeud(Exception):
    def __init__(self, noeud: str, message: str):
        super().__init__(f"{noeud or 'nœud inconnu'} : {message}")
        self.noeud = noeud


def tombe_pendant_interpolation(e: Exception, total: int) -> bool:
    """Le moteur est tombé PENDANT RIFE : erreur du nœud RIFE, ou chute après la dernière fenêtre."""
    if isinstance(e, ErreurNoeud):
        return e.noeud == "RIFE VFI"
    if isinstance(e, MoteurTombe):
        return e.fenetres >= nombre_fenetres(total)
    return False


def requete(methode: str, chemin: str, corps: dict | None = None, delai: float = 30) -> tuple[int, dict]:
    donnees = json.dumps(corps).encode() if corps is not None else None
    req = urllib.request.Request(COMFY_URL + chemin, data=donnees, method=methode,
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=delai) as r:
            brut = r.read()
            return r.status, (json.loads(brut) if brut else {})
    except urllib.error.HTTPError as e:
        brut = e.read()
        try:
            return e.code, json.loads(brut)
        except ValueError:
            return e.code, {"error": brut.decode(errors="replace")[:500]}


def comfy_repond() -> bool:
    try:
        return requete("GET", "/system_stats", delai=5)[0] == 200
    except OSError:
        return False


def taille_journal() -> int:
    try:
        return COMFY_LOG.stat().st_size
    except OSError:
        return 0


def fenetres_commencees(depuis: int) -> int:
    """Fenêtres commencées depuis la soumission : lignes « Sampling audio indices A-B » distinctes."""
    try:
        with open(COMFY_LOG, "rb") as f:
            f.seek(depuis)
            texte = f.read().decode("utf-8", errors="replace")
    except OSError:
        return 0
    return len(set(re.findall(r"Sampling audio indices (\d+-\d+)", texte)))


def erreur_du_moteur(entree: dict) -> tuple[str, str]:
    for nom, msg in entree.get("status", {}).get("messages", []):
        if nom == "execution_error":
            return str(msg.get("node_type", "")), str(msg.get("exception_message", ""))[:500]
    return "", "erreur inconnue"


def executer(g: dict, total: int, debut: float) -> Path:
    """Soumet le graphe et attend la vidéo. Lève MoteurTombe si ComfyUI ne répond plus."""
    depuis = taille_journal()
    code, rep = requete("POST", "/prompt", {"prompt": g, "client_id": uuid.uuid4().hex})
    if code != 200 or "prompt_id" not in rep:
        raise RuntimeError(f"graphe refusé par ComfyUI : {json.dumps(rep)[:800]}")
    prompt_id = rep["prompt_id"]
    derniere_progression = 0.0
    sans_reponse_depuis: float | None = None
    while True:
        maintenant = time.monotonic()
        if maintenant - debut > ATTENTE_COMFY_SEC:
            try:
                requete("POST", "/interrupt", {})
            except OSError:
                pass
            raise RuntimeError(f"pas de vidéo après {ATTENTE_COMFY_SEC} s : travail interrompu")
        if maintenant - derniere_progression >= PROGRESSION_SEC:
            log(f"gen PROGRESSION images={images_faites(fenetres_commencees(depuis), total)}/{total}")
            derniere_progression = maintenant
        try:
            code, historique = requete("GET", f"/history/{prompt_id}", delai=10)
            sans_reponse_depuis = None
        except OSError:
            sans_reponse_depuis = sans_reponse_depuis or maintenant
            if maintenant - sans_reponse_depuis > 60 and not comfy_repond():
                raise MoteurTombe(fenetres_commencees(depuis))
            time.sleep(2)
            continue
        entree = historique.get(prompt_id) or {}
        statut = entree.get("status", {})
        if statut.get("status_str") == "error":
            raise ErreurNoeud(*erreur_du_moteur(entree))
        if statut.get("completed"):
            for sortie in entree.get("outputs", {}).values():
                for video in sortie.get("gifs", []):
                    if video.get("fullpath"):
                        log(f"gen PROGRESSION images={total}/{total}")
                        return Path(video["fullpath"])
            raise RuntimeError("ComfyUI a fini sans rendre de vidéo")
        time.sleep(2)


def relancer_moteur() -> None:
    log("gen moteur tombé : relance de ComfyUI")
    subprocess.run(["bash", str(SETUP)], check=True, timeout=1800)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--audio", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--height", type=int, default=1280)
    p.add_argument("--job-id", default=uuid.uuid4().hex[:12])
    a = p.parse_args()
    debut = time.monotonic()

    # Refus rapide (moins de 10 s) si la machine est sous le plancher physique.
    mem = lire_memoire()
    duree = duree_media(Path(a.audio))
    total = images_alignees(duree)
    besoin = plancher_ram(total, a.width, a.height)
    if mem.ram_libre < besoin or mem.vram_totale < PLANCHER_VRAM:
        log(f"gen REFUS mémoire : RAM libre {mem.ram_libre / GIO:.1f} Gio (il faut {besoin / GIO:.1f}), "
            f"carte {mem.vram_totale / GIO:.1f} Gio (il faut {PLANCHER_VRAM / GIO:.0f})")
        return 3

    rife = interpolation_possible(mem.ram_libre, total, a.width, a.height)
    blocs = blocs_a_echanger(mem.vram_totale)
    mode = attention(mem.capacite_majeure)
    log(f"gen audio {duree:.2f} s -> {total} images ({nombre_fenetres(total)} fenêtres), attention {mode}, "
        f"blockswap {blocs}, RIFE {'oui' if rife else 'non'}")

    entree = COMFY_DIR / "input"
    entree.mkdir(parents=True, exist_ok=True)
    nom_image = f"it_{a.job_id}{Path(a.image).suffix or '.png'}"
    nom_audio = f"it_{a.job_id}.wav"
    shutil.copyfile(a.image, entree / nom_image)
    completer_audio(Path(a.audio), entree / nom_audio, total)
    prefixe = f"infinitetalk/{a.job_id}"
    try:
        try:
            video = executer(graphe(nom_image, nom_audio, total, a.width, a.height, prefixe, blocs, mode, rife), total, debut)
        except (MoteurTombe, ErreurNoeud) as e:
            if not (rife and tombe_pendant_interpolation(e, total)):
                raise
            log(f"gen l'interpolation a échoué ({e}) : même travail sans elle")
            if isinstance(e, MoteurTombe) or not comfy_repond():
                relancer_moteur()
            video = executer(graphe(nom_image, nom_audio, total, a.width, a.height, prefixe, blocs, mode, False), total, debut)
        sortie = Path(a.out)
        sortie.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(video), sortie)
        log(f"gen DONE in {time.monotonic() - debut:.0f}s -> {sortie}")
        return 0
    except Exception as e:  # noqa: BLE001 - le worker lit le message
        log(f"gen ERREUR {e}")
        return 1
    finally:
        for nom in (nom_image, nom_audio):
            (entree / nom).unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
