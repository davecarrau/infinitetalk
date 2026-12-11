#!/usr/bin/env python3
"""Boucle de la machine GPU : demande un travail au serveur MASSCONTENT, fabrique la vidéo
(generate.py), la dépose sur l'URL présignée, rend compte, recommence.

Variables d'environnement (aucune valeur dans ce dépôt) :
  MASSCONTENT_BASE_URL  adresse publique du serveur (sans / final)
  WORKER_SECRET         le SEUL secret de la machine (en-tête x-pipeline-secret)
  IDLE_EXIT_SECONDS     sans travail depuis ce délai -> demande d'arrêt puis sortie (600)
  HEARTBEAT_SECONDS     intervalle des nouvelles pendant une génération (45)
  POLL_EMPTY_SECONDS    attente quand il n'y a pas de travail (10)
  RUNPOD_POD_ID / NOVITA_WORKER_NAME  identifiant de la machine

Aucune clé RunPod ni identifiant AWS ici : les fichiers passent par des URL présignées et l'arrêt
de la machine est demandé au serveur.

Contrat avec le serveur (JSON, en-tête x-pipeline-secret) :
  POST /api/workers/runpod/claim     {machineId, memoire{ramLibreOctets, vramTotaleOctets, vramLibreOctets}}
       -> 204 ou corps vide = rien ; sinon {jobId, imageUrl, audioUrl, uploadUrl, width, height}
  POST /api/workers/runpod/progress  {machineId, jobId, imagesFaites, imagesTotal, imagesParSeconde, journal[]}
  POST /api/workers/runpod/complete  {machineId, jobId, ok, durationMs, videoDurationSec | error}
  POST /api/workers/runpod/terminate {machineId, raison}
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Callable

SCRIPTS = Path(__file__).resolve().parent
PYTHON = sys.executable
TRAVAUX = Path(os.environ.get("WORKSPACE", "/workspace")) / "travaux"
COMFY_URL = "http://127.0.0.1:8188"

DELAI_GENERATION_SEC = 7200  # > 5 400 s d'attente de ComfyUI dans generate.py
DEPOT_ESSAIS = 4
DEPOT_BUDGET_SEC = 960
DEPOT_PAUSES_SEC = (15, 60, 180)
DELAI_SERVEUR_SEC = 30


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {message}", flush=True)


def entier_env(nom: str, defaut: int) -> int:
    try:
        return int(os.environ.get(nom, "") or defaut)
    except ValueError:
        return defaut


def machine_id() -> str:
    return os.environ.get("RUNPOD_POD_ID") or os.environ.get("NOVITA_WORKER_NAME") or os.uname().nodename


# ---- Dépôt du MP4 (pur côté décision, testé) -------------------------------------------------


def rejouable(code_http: int, code_curl: int) -> bool:
    """Erreur réseau (curl en échec, pas de réponse), 408, 429 ou 5xx : on rejoue. Refus net : jamais."""
    if code_curl != 0 or code_http == 0:
        return True
    return code_http in (408, 429) or 500 <= code_http <= 599


def deposer(fichier: Path, url: str,
            lancer: Callable[[list[str]], subprocess.CompletedProcess] | None = None,
            dormir: Callable[[float], None] = time.sleep,
            horloge: Callable[[], float] = time.monotonic) -> tuple[bool, str]:
    """PUT du MP4 par curl : 4 essais en 960 s au plus. Rend (réussi, explication)."""
    lancer = lancer or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True))
    debut = horloge()
    dernier = ""
    for essai in range(1, DEPOT_ESSAIS + 1):
        reste = DEPOT_BUDGET_SEC - (horloge() - debut)
        if reste <= 5:
            break
        r = lancer(["curl", "-sS", "-o", os.devnull, "-w", "%{http_code}", "-X", "PUT",
                    "-H", "Content-Type: video/mp4", "--upload-file", str(fichier),
                    "--connect-timeout", "20", "--max-time", str(int(reste)), url])
        try:
            code = int((r.stdout or "0").strip()[-3:] or 0)
        except ValueError:
            code = 0
        if r.returncode == 0 and 200 <= code <= 299:
            return True, f"déposé (essai {essai})"
        dernier = f"HTTP {code}" if code else f"erreur réseau (curl {r.returncode})"
        if not rejouable(code, r.returncode):
            return False, f"dépôt refusé : {dernier}"
        log(f"dépôt : essai {essai} raté ({dernier})")
        if essai < DEPOT_ESSAIS:
            pause = DEPOT_PAUSES_SEC[min(essai - 1, len(DEPOT_PAUSES_SEC) - 1)]
            if horloge() - debut + pause >= DEPOT_BUDGET_SEC:
                break
            dormir(pause)
    return False, f"dépôt impossible en {DEPOT_BUDGET_SEC} s : {dernier}"


# ---- Serveur MASSCONTENT ---------------------------------------------------------------------


class Serveur:
    def __init__(self, base: str, secret: str):
        self.base = base.rstrip("/")
        self.secret = secret

    def post(self, chemin: str, corps: dict) -> tuple[int, dict | None]:
        req = urllib.request.Request(
            self.base + chemin, data=json.dumps(corps).encode(), method="POST",
            headers={"content-type": "application/json", "x-pipeline-secret": self.secret},
        )
        try:
            with urllib.request.urlopen(req, timeout=DELAI_SERVEUR_SEC) as r:
                brut = r.read()
                return r.status, (json.loads(brut) if brut.strip() else None)
        except urllib.error.HTTPError as e:
            return e.code, None


def memoire() -> dict:
    ram = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for ligne in f:
                if ligne.startswith("MemAvailable:"):
                    ram = int(ligne.split()[1]) * 1024
    except OSError:
        pass
    vram_totale = vram_libre = 0
    try:
        sortie = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=10, check=True).stdout.splitlines()[0]
        t, l = (int(float(x)) * 1024 * 1024 for x in sortie.split(","))
        vram_totale, vram_libre = t, l
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return {"ramLibreOctets": ram, "vramTotaleOctets": vram_totale, "vramLibreOctets": vram_libre}


def telecharger(url: str, dest: Path) -> None:
    for essai in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
                while bloc := r.read(1 << 20):
                    f.write(bloc)
            return
        except (OSError, urllib.error.URLError):
            if essai == 2:
                raise
            time.sleep(5 * (essai + 1))


def duree_mp4(chemin: Path) -> float:
    return float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(chemin)],
        capture_output=True, text=True, timeout=60, check=True).stdout.strip())


def liberer_comfy() -> None:
    """Après CHAQUE travail : modèles déchargés et mémoire rendue."""
    try:
        req = urllib.request.Request(COMFY_URL + "/free", data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                     method="POST", headers={"content-type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
    except OSError as e:
        log(f"ComfyUI /free a échoué : {e}")


def interrompre_comfy() -> None:
    try:
        req = urllib.request.Request(COMFY_URL + "/interrupt", data=b"{}", method="POST", headers={"content-type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()
    except OSError:
        pass


# ---- Un travail ------------------------------------------------------------------------------

PROGRESSION = re.compile(r"gen PROGRESSION images=(\d+)/(\d+)")


class Suivi:
    """Ce que generate.py raconte : 50 dernières lignes et progression."""

    def __init__(self) -> None:
        self.lignes: deque[str] = deque(maxlen=50)
        self.faites = 0
        self.total = 0
        self.debut = time.monotonic()
        self.verrou = threading.Lock()

    def lire(self, ligne: str) -> None:
        with self.verrou:
            self.lignes.append(ligne)
            m = PROGRESSION.search(ligne)
            if m:
                self.faites, self.total = int(m.group(1)), int(m.group(2))

    def etat(self) -> dict:
        with self.verrou:
            ecoule = max(1e-6, time.monotonic() - self.debut)
            return {"imagesFaites": self.faites, "imagesTotal": self.total,
                    "imagesParSeconde": round(self.faites / ecoule, 3), "journal": list(self.lignes)}


def generer(job: dict, dossier: Path, serveur: Serveur, battement: int) -> Path:
    image = dossier / ("image" + (Path(job["imageUrl"].split("?")[0]).suffix or ".png"))
    audio = dossier / ("audio" + (Path(job["audioUrl"].split("?")[0]).suffix or ".mp3"))
    sortie = dossier / "video.mp4"
    telecharger(job["imageUrl"], image)
    telecharger(job["audioUrl"], audio)

    suivi = Suivi()
    proc = subprocess.Popen(
        [PYTHON, "-u", str(SCRIPTS / "generate.py"), "--image", str(image), "--audio", str(audio), "--out", str(sortie),
         "--width", str(job.get("width", 720)), "--height", str(job.get("height", 1280)), "--job-id", str(job["jobId"])],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True,
    )

    def lecteur() -> None:
        assert proc.stdout is not None
        for ligne in proc.stdout:
            ligne = ligne.rstrip("\n")
            print(ligne, flush=True)
            suivi.lire(ligne)

    fini = threading.Event()

    def nouvelles() -> None:
        while not fini.wait(battement):
            try:
                serveur.post("/api/workers/runpod/progress", {"machineId": machine_id(), "jobId": job["jobId"], **suivi.etat()})
            except OSError as e:
                log(f"progression non envoyée : {e}")

    fils = [threading.Thread(target=lecteur, daemon=True), threading.Thread(target=nouvelles, daemon=True)]
    for f in fils:
        f.start()
    try:
        code = proc.wait(timeout=DELAI_GENERATION_SEC)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        interrompre_comfy()
        raise RuntimeError(f"génération arrêtée après {DELAI_GENERATION_SEC} s")
    finally:
        fini.set()
        fils[0].join(timeout=10)
    if code != 0 or not sortie.exists():
        dernieres = [l for l in suivi.lignes if "gen ERREUR" in l or "gen REFUS" in l]
        raise RuntimeError(dernieres[-1] if dernieres else f"generate.py a échoué (code {code})")
    return sortie


def traiter(job: dict, serveur: Serveur, battement: int) -> None:
    debut = time.monotonic()
    dossier = TRAVAUX / str(job["jobId"])
    dossier.mkdir(parents=True, exist_ok=True)
    resultat: dict = {"machineId": machine_id(), "jobId": job["jobId"]}
    try:
        video = generer(job, dossier, serveur, battement)
        duree = duree_mp4(video)
        ok, explication = deposer(video, job["uploadUrl"])
        if not ok:
            raise RuntimeError(explication)
        resultat.update(ok=True, durationMs=int((time.monotonic() - debut) * 1000), videoDurationSec=duree)
        log(f"travail {job['jobId']} : fait ({duree:.1f} s de vidéo, {explication})")
    except Exception as e:  # noqa: BLE001 - toute erreur est rendue au serveur
        resultat.update(ok=False, durationMs=int((time.monotonic() - debut) * 1000), error=str(e)[:1000])
        log(f"travail {job['jobId']} : échec ({e})")
    finally:
        liberer_comfy()
        for f in dossier.glob("*"):
            f.unlink(missing_ok=True)
        dossier.rmdir()
    for essai in range(5):
        try:
            code, _ = serveur.post("/api/workers/runpod/complete", resultat)
            if 200 <= code < 300:
                return
            log(f"complete : HTTP {code}")
        except OSError as e:
            log(f"complete non envoyé : {e}")
        time.sleep(10 * (essai + 1))


def main() -> int:
    base = os.environ.get("MASSCONTENT_BASE_URL", "")
    secret = os.environ.get("WORKER_SECRET", "")
    if not base or not secret or base.startswith("REMPLACE_ICI_") or secret.startswith("REMPLACE_ICI_"):
        log("MASSCONTENT_BASE_URL ou WORKER_SECRET absent : rien à faire")
        return 2
    inactif_max = entier_env("IDLE_EXIT_SECONDS", 600)
    battement = entier_env("HEARTBEAT_SECONDS", 45)
    attente_vide = entier_env("POLL_EMPTY_SECONDS", 10)
    serveur = Serveur(base, secret)
    dernier_travail = time.monotonic()
    log(f"worker prêt (machine {machine_id()})")
    while True:
        job = None
        try:
            code, corps = serveur.post("/api/workers/runpod/claim", {"machineId": machine_id(), "memoire": memoire()})
            if code == 200 and corps and corps.get("jobId"):
                job = corps
            elif code not in (200, 204):
                log(f"claim : HTTP {code}")
        except (OSError, ValueError) as e:
            log(f"claim impossible : {e}")
        if job:
            log(f"travail {job['jobId']} : pris")
            traiter(job, serveur, battement)
            dernier_travail = time.monotonic()
            continue
        if time.monotonic() - dernier_travail >= inactif_max:
            log(f"aucun travail depuis {inactif_max} s : demande d'arrêt")
            try:
                serveur.post("/api/workers/runpod/terminate", {"machineId": machine_id(), "raison": f"inactif {inactif_max} s"})
            except OSError as e:
                log(f"terminate non envoyé : {e}")
            return 0
        time.sleep(attente_vide)


if __name__ == "__main__":
    sys.exit(main())
