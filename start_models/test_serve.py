"""serve.py's planning, on the real catalog: nothing is started. Run: python3 -m unittest test_serve (in start_models/)."""
import tempfile
import unittest
from pathlib import Path

import serve as S


class Plan(unittest.TestCase):
    def setUp(self):
        self.cat = S.load_catalog()

    def test_bonsai_with_drafting_and_three_slots_fits_only_a_little_less_than_141K(self):
        shape, est = S.resolve(self.cat, "bonsai25-27b-mtp", S.Shape(3, 141000, spec=True), free_gib=15.9)
        self.assertTrue(est["fits"])
        self.assertEqual(shape.threads, self.cat["machine"]["cpu_cores"])
        with self.assertRaises(S.Refused) as e:
            S.resolve(self.cat, "bonsai25-27b-mtp", S.Shape(3, 160000, spec=True), free_gib=15.9)
        self.assertIn("largest window that fits with 3 slots is 141312", str(e.exception))   # the card died at 160K with drafting (2026-12-09)

    def test_without_drafting_160K_with_three_slots_fits(self):
        shape, est = S.resolve(self.cat, "bonsai25-27b-mtp", S.Shape(3, 160000, spec=False), free_gib=15.9)
        self.assertTrue(est["fits"])
        self.assertFalse(est["spec"])

    def test_too_much_is_refused_with_the_largest_window_that_fits(self):
        with self.assertRaises(S.Refused) as e:
            S.resolve(self.cat, "bonsai25-27b-mtp", S.Shape(4, 200000), free_gib=15.8)
        self.assertIn("the largest window that fits with 4 slots is", str(e.exception))

    def test_a_busy_card_fits_less(self):
        self.assertLess(S.fit_ctx(self.cat, "bonsai25-27b-mtp", 3, free_gib=11.0), S.fit_ctx(self.cat, "bonsai25-27b-mtp", 3, free_gib=15.8))

    def test_a_mixture_of_experts_keeps_as_few_layers_in_ram_as_fit(self):
        shape, est = S.resolve(self.cat, "qwen36-35b-a3b", S.Shape(1, 16384), free_gib=15.8)
        self.assertGreater(shape.cpu_moe, 0)
        fewer = S.estimate(self.cat, "qwen36-35b-a3b", S.Shape(1, 16384, None, None, shape.cpu_moe - 1), free_gib=15.8)
        self.assertFalse(fewer["fits"])
        self.assertGreater(est["ram_gib"], 1.0)

    def test_the_command_line(self):
        shape, _ = S.resolve(self.cat, "bonsai25-27b-mtp", S.Shape(3, 140000, spec=False))
        a = S.argv(self.cat, "bonsai25-27b-mtp", shape)
        for part in (["-np", "3"], ["-c", "140000"], ["--fit", "off"]):
            self.assertIn(" ".join(part), " ".join(a))
        self.assertIn("--kv-unified", a)
        self.assertNotIn("--spec-type", a)

    def test_qwen4_with_images_is_the_text_model_plus_its_vision_tower_in_the_shape_of_its_start_script(self):
        text, see = self.cat["models"]["qwen4-35b-a3b"], self.cat["models"]["qwen4-35b-a3b-vision"]
        self.assertEqual(text["file"], see["file"])
        shape, est = S.resolve(self.cat, "qwen4-35b-a3b-vision", S.Shape(1, 196608), free_gib=15.98)
        self.assertEqual(est["vram_gib"]["vision"], 0.97)
        a = S.argv(self.cat, "qwen4-35b-a3b-vision", shape)
        script = (S.HERE / "startQ4-35B-A3B-192k-vision-gguf.sh").read_text().split("llama-server \\\n", 1)[1].replace("\\\n", " ")
        said = " ".join(script.split()).replace("-ncmoe", "--n-cpu-moe")
        line = " ".join(a)
        for flag in ("-m", "--n-cpu-moe", "-c", "-np", "-fa", "--cache-type-k", "--cache-type-v", "--cache-ram", "-ctxcp", "--mmproj", "--image-max-tokens"):
            part = f" {flag} {a[a.index(flag) + 1]} "
            self.assertIn(part, f" {said} ", "the launcher and the start script differ")
            self.assertIn(part, f" {line} ")
        plain, est = S.resolve(self.cat, "qwen4-35b-a3b", S.Shape(3, 68608), free_gib=15.98)
        self.assertNotIn("--mmproj", S.argv(self.cat, "qwen4-35b-a3b", plain))
        self.assertEqual(est["vram_gib"]["vision"], 0.0)

    def test_free_memory_is_read_from_sysfs(self):
        with tempfile.TemporaryDirectory() as d:
            dev = Path(d) / "card1" / "device"
            dev.mkdir(parents=True)
            (dev / "mem_info_vram_total").write_text(str(17163091968))
            (dev / "mem_info_vram_used").write_text(str(4 * S.GIB))
            cat = {**self.cat, "machine": {**self.cat["machine"], "gpu_pci": ""}}
            self.assertAlmostEqual(S.free_vram_gib(cat, d), 17163091968 / S.GIB - 4, places=2)


if __name__ == "__main__":
    unittest.main()
