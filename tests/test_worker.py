"""Tests de worker.py : rejeu du dépôt et lecture de la progression."""
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import worker as w  # noqa: E402


class Faux:
    """curl simulé + horloge simulée (chaque essai dure `duree_essai` secondes)."""

    def __init__(self, reponses, duree_essai=1.0):
        self.reponses = list(reponses)
        self.t = 0.0
        self.appels = []
        self.pauses = []
        self.duree_essai = duree_essai

    def lancer(self, cmd):
        self.appels.append(cmd)
        self.t += self.duree_essai
        code_curl, http = self.reponses.pop(0)
        return subprocess.CompletedProcess(cmd, code_curl, stdout=http, stderr="")

    def dormir(self, s):
        self.pauses.append(s)
        self.t += s

    def horloge(self):
        return self.t

    def deposer(self):
        return w.deposer(Path("video.mp4"), "https://exemple/put?sig=1", self.lancer, self.dormir, self.horloge)


class Depot(unittest.TestCase):
    def test_reussi_du_premier_coup(self):
        f = Faux([(0, "200")])
        self.assertEqual(f.deposer()[0], True)
        self.assertEqual(len(f.appels), 1)
        cmd = f.appels[0]
        self.assertIn("PUT", cmd)
        self.assertIn("--upload-file", cmd)

    def test_rejoue_sur_reseau_408_429_5xx(self):
        f = Faux([(7, "000"), (0, "503"), (0, "429"), (0, "200")])
        ok, msg = f.deposer()
        self.assertTrue(ok, msg)
        self.assertEqual(len(f.appels), 4)
        f = Faux([(0, "408"), (0, "200")])
        self.assertTrue(f.deposer()[0])

    def test_jamais_de_rejeu_sur_un_refus_net(self):
        for code in ("403", "400", "404"):
            f = Faux([(0, code), (0, "200")])
            ok, msg = f.deposer()
            self.assertFalse(ok)
            self.assertEqual(len(f.appels), 1, code)
            self.assertIn("refusé", msg)

    def test_au_plus_4_essais(self):
        f = Faux([(0, "500")] * 10)
        self.assertFalse(f.deposer()[0])
        self.assertEqual(len(f.appels), 4)

    def test_tout_tient_en_960_s(self):
        # Essais très longs : le délai de chaque curl est borné par ce qui reste du budget.
        f = Faux([(28, "000")] * 10, duree_essai=400)
        self.assertFalse(f.deposer()[0])
        self.assertLessEqual(f.t, 960 + 400)  # le dernier essai lancé ne dépasse pas son --max-time
        for cmd in f.appels:
            self.assertLessEqual(int(cmd[cmd.index("--max-time") + 1]), 960)
        self.assertLess(len(f.appels), 4)

    def test_decision_de_rejeu(self):
        self.assertTrue(w.rejouable(0, 7))
        self.assertTrue(w.rejouable(502, 0))
        self.assertTrue(w.rejouable(408, 0))
        self.assertFalse(w.rejouable(403, 0))
        self.assertFalse(w.rejouable(413, 0))


class Progression(unittest.TestCase):
    def test_lecture_du_journal_de_generate(self):
        s = w.Suivi()
        for i in range(60):
            s.lire(f"ligne {i}")
        s.lire("gen PROGRESSION images=153/1305")
        e = s.etat()
        self.assertEqual((e["imagesFaites"], e["imagesTotal"]), (153, 1305))
        self.assertEqual(len(e["journal"]), 50)
        self.assertEqual(e["journal"][-1], "gen PROGRESSION images=153/1305")

    def test_delais_etages(self):
        import generate as g
        self.assertLess(g.ATTENTE_COMFY_SEC, w.DELAI_GENERATION_SEC)
        self.assertEqual((g.ATTENTE_COMFY_SEC, w.DELAI_GENERATION_SEC), (5400, 7200))


if __name__ == "__main__":
    unittest.main()
