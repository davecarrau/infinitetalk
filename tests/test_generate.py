"""Tests de generate.py (ce qui se teste sans carte graphique). Lancer : python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import generate as g  # noqa: E402

GIO = 1024**3


def images_de_la_boucle(longueur_audio: int) -> int:
    """Rejoue la boucle de multitalk_loop.py (ComfyUI-WanVideoWrapper) : première fenêtre de 81
    images, puis +72 (81 - 9 reprises) tant que la fin de fenêtre n'a pas atteint l'audio."""
    debut, fin, images, premiere = 0, 81, 0, True
    while True:
        images += 81 if premiere else 81 - 9
        if not premiere and arrive:
            return images
        premiere = False
        debut += 81 - 9
        fin = debut + 81
        arrive = fin >= longueur_audio
        if 81 >= longueur_audio:  # une seule fenêtre suffit
            return images


class Fenetres(unittest.TestCase):
    def test_alignement_81_plus_72k(self):
        self.assertEqual(g.images_alignees(0.4), 81)
        self.assertEqual(g.images_alignees(81 / 25), 81)
        self.assertEqual(g.images_alignees(82 / 25), 153)
        self.assertEqual(g.images_alignees(153 / 25), 153)
        self.assertEqual(g.images_alignees(154 / 25), 225)
        self.assertEqual(g.images_alignees(50.0), 1305)  # 1 250 images -> 81 + 72 x 17

    def test_toujours_une_fin_de_fenetre_et_jamais_plus_court_que_l_audio(self):
        for centiemes in range(1, 6001, 7):
            d = centiemes / 100
            n = g.images_alignees(d)
            self.assertEqual((n - 81) % 72, 0)
            self.assertGreaterEqual(n / 25, d - 1e-9)
            if d * 25 > 81:
                self.assertLess(n - d * 25, 72)  # moins d'une fenêtre de silence

    def test_la_boucle_du_noeud_produit_exactement_ce_nombre(self):
        for k in range(0, 25):
            n = 81 + 72 * k
            self.assertEqual(images_de_la_boucle(n), n, f"k={k}")

    def test_nombre_de_fenetres_et_images_faites(self):
        self.assertEqual(g.nombre_fenetres(81), 1)
        self.assertEqual(g.nombre_fenetres(1305), 18)
        self.assertEqual(g.images_faites(0, 1305), 0)
        self.assertEqual(g.images_faites(1, 1305), 0)
        self.assertEqual(g.images_faites(2, 1305), 81)
        self.assertEqual(g.images_faites(3, 1305), 153)
        self.assertEqual(g.images_faites(40, 1305), 1305)


class Memoire(unittest.TestCase):
    def test_interpolation_seulement_si_3_fois_les_images_marge_1_6(self):
        octets = g.octets_images(1305, 720, 1280)
        self.assertTrue(g.interpolation_possible(int(3 * octets * 1.6) + 1, 1305, 720, 1280))
        self.assertFalse(g.interpolation_possible(int(3 * octets * 1.6) - 1, 1305, 720, 1280))

    def test_plancher(self):
        self.assertGreater(g.plancher_ram(1305, 720, 1280), g.PLANCHER_RAM)

    def test_blockswap_et_attention(self):
        self.assertEqual(g.blocs_a_echanger(24 * GIO), 20)
        self.assertEqual(g.blocs_a_echanger(32 * GIO), 10)
        self.assertEqual(g.attention(12), "sageattn")
        self.assertEqual(g.attention(8), "sdpa")
        self.assertEqual(g.attention(9), "sdpa")


class Graphe(unittest.TestCase):
    def graphe(self, rife):
        return g.graphe("i.png", "a.wav", 153, 720, 1280, "infinitetalk/x", 10, "sageattn", rife)

    def test_liens_valides(self):
        for rife in (True, False):
            gr = self.graphe(rife)
            for noeud in gr.values():
                for v in noeud["inputs"].values():
                    if isinstance(v, list):
                        self.assertIn(v[0], gr)

    def test_reglages_fixes(self):
        gr = self.graphe(False)
        s = gr["16"]["inputs"]
        self.assertEqual((s["steps"], s["scheduler"], s["shift"], s["cfg"]), (4, "euler", 3.0, 1.0))
        self.assertEqual(gr["14"]["inputs"]["audio_scale"], 1.0)
        self.assertEqual(gr["15"]["inputs"]["colormatch"], "mkl")
        self.assertEqual(gr["15"]["inputs"]["mode"], "infinitetalk")
        self.assertEqual(gr["15"]["inputs"]["frame_window_size"], 81)
        self.assertEqual(gr["15"]["inputs"]["motion_frame"], 9)
        self.assertEqual(gr["14"]["inputs"]["num_frames"], 153)
        self.assertEqual(gr["4"]["inputs"]["model"], "Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors")
        self.assertIn("lightx2v", gr["3"]["inputs"]["lora"])
        self.assertEqual(gr["6"]["inputs"]["positive_prompt"], g.PROMPT)

    def test_jamais_sageattention_3_ni_torch_compile(self):
        for rife in (True, False):
            texte = str(self.graphe(rife))
            self.assertNotIn("sageattn_3", texte)
            self.assertNotIn("compile_args", texte)
            self.assertNotIn("TorchCompile", texte)
        self.assertFalse(self.graphe(True)["18"]["inputs"]["torch_compile"])

    def test_rife_x2_passe_a_50_images_par_seconde(self):
        self.assertEqual(self.graphe(True)["19"]["inputs"]["frame_rate"], 50)
        self.assertEqual(self.graphe(True)["19"]["inputs"]["images"], ["18", 0])
        self.assertEqual(self.graphe(False)["19"]["inputs"]["frame_rate"], 25)
        self.assertNotIn("18", self.graphe(False))


class Rejeu(unittest.TestCase):
    def test_rejeu_sans_interpolation_seulement_si_le_moteur_tombe_pendant_elle(self):
        self.assertTrue(g.tombe_pendant_interpolation(g.ErreurNoeud("RIFE VFI", "CUDA out of memory"), 153))
        self.assertFalse(g.tombe_pendant_interpolation(g.ErreurNoeud("WanVideoSampler", "x"), 153))
        self.assertTrue(g.tombe_pendant_interpolation(g.MoteurTombe(2), 153))  # 153 images = 2 fenêtres
        self.assertFalse(g.tombe_pendant_interpolation(g.MoteurTombe(1), 153))
        self.assertFalse(g.tombe_pendant_interpolation(RuntimeError("x"), 153))


if __name__ == "__main__":
    unittest.main()


class FauxComfy(unittest.TestCase):
    """executer() contre un faux ComfyUI (POST /prompt, GET /history/{id}) sur un port local."""

    def lancer(self, historique, code_prompt=200):
        import http.server
        import json
        import threading

        class H(http.server.BaseHTTPRequestHandler):
            def reponse(self, code, corps):
                brut = json.dumps(corps).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(brut)))
                self.end_headers()
                self.wfile.write(brut)

            def do_POST(self):
                self.rfile.read(int(self.headers.get("content-length", 0)))
                if code_prompt != 200:
                    self.reponse(code_prompt, {"error": "invalid", "node_errors": {"16": "x"}})
                else:
                    self.reponse(200, {"prompt_id": "p1", "number": 1, "node_errors": {}})

            def do_GET(self):
                self.reponse(200, {"p1": historique} if self.path == "/history/p1" else {})

            def log_message(self, *a):
                pass

        s = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        self.addCleanup(s.shutdown)
        g.COMFY_URL = f"http://127.0.0.1:{s.server_port}"
        g.PROGRESSION_SEC = 0

    def test_video_rendue(self):
        import time
        self.lancer({"status": {"status_str": "success", "completed": True, "messages": []},
                     "outputs": {"19": {"gifs": [{"fullpath": "/w/ComfyUI/output/infinitetalk/x_00001-audio.mp4"}]}}})
        self.assertEqual(str(g.executer({}, 153, time.monotonic())).replace("\\", "/"),
                         "/w/ComfyUI/output/infinitetalk/x_00001-audio.mp4")

    def test_erreur_rife_reconnue(self):
        import time
        self.lancer({"status": {"status_str": "error", "completed": False, "messages": [
            ["execution_start", {}], ["execution_error", {"node_type": "RIFE VFI", "exception_message": "CUDA out of memory"}]]}})
        with self.assertRaises(g.ErreurNoeud) as e:
            g.executer({}, 153, time.monotonic())
        self.assertTrue(g.tombe_pendant_interpolation(e.exception, 153))

    def test_graphe_refuse(self):
        import time
        self.lancer({}, code_prompt=400)
        with self.assertRaises(RuntimeError):
            g.executer({}, 153, time.monotonic())
