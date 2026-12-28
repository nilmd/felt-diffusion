import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path
from PIL import Image, ImageDraw
from feltdiffusion.images import prepare, contact_sheet
from feltdiffusion.style import subject_prompt
from feltdiffusion.benchmark import plan, main, compute_precision, classify_result, assert_finite, NumericalError, load_lcm_adapter, result_counts, write_review

class BaselineTests(unittest.TestCase):
    def test_padding_and_size(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"photo.png"
            Image.new("RGB",(400,200),"red").save(p)
            out=prepare(p)
            self.assertEqual(out.size,(512,512))
            self.assertEqual(out.getpixel((0,0)),(255,255,255))
            self.assertEqual(out.getpixel((256,256)),(255,0,0))
    def test_transparency(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"image.png"
            Image.new("RGBA",(512,512),(255,0,0,0)).save(p)
            self.assertEqual(prepare(p).getpixel((256,256)),(255,255,255))
    def test_foreground_crop_and_center(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"subject.png"
            src=Image.new("RGBA",(600,400),(0,0,0,0))
            ImageDraw.Draw(src).rectangle((400,100,499,199),fill=(255,0,0,255))
            src.save(p)
            out=prepare(p,foreground=True)
            self.assertEqual(out.size,(512,512))
            self.assertEqual(out.getpixel((256,256)),(255,0,0))
            self.assertEqual(out.getpixel((0,0)),(255,255,255))
            self.assertEqual(out.getpixel((72,72)),(255,0,0))
    def test_foreground_rejects_opaque_and_empty(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"subject.png"
            for alpha in (255,0):
                Image.new("RGBA",(80,80),(255,0,0,alpha)).save(p)
                with self.assertRaises(ValueError):
                    prepare(p,foreground=True)
    def test_foreground_matrix(self):
        rows=plan("lcm",experiment="E02FG")
        self.assertEqual([(x["prompt_profile"],x["strength"]) for x in rows],
                         [("subject",0.65),("subject",0.85)])
    def test_plan(self):
        self.assertEqual(len(plan("all")),4)
        self.assertEqual(len(plan("lcm")),2)
        self.assertTrue(all(x["steps"]==8 for x in plan("lcm")))
    def test_single_strength(self):
        self.assertEqual(len(plan("standard", 0.65)),1)
        self.assertEqual(len(plan("all", 0.85)),2)
    def test_e02_matrix(self):
        rows = plan("all", experiment="E02")
        self.assertEqual(len(rows), 6)
        self.assertEqual([x["method"] for x in rows], ["ddim"]*3+["lcm"]*3)
        self.assertEqual([(x["prompt_profile"],x["strength"]) for x in rows[:3]],
                         [("base",0.85),("subject",0.85),("subject",0.95)])
        self.assertEqual(len(plan("all",0.95,"E02")),2)
    def test_subject_prompt(self):
        prompt = subject_prompt("white cup with handle")
        self.assertIn("white cup with handle",prompt)
        self.assertIn("felt-tip marker",prompt)
        with self.assertRaises(ValueError):
            subject_prompt(" ")
        with self.assertRaises(ValueError):
            subject_prompt("x"*101)
    def test_e02_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"image.png"
            Image.new("RGB",(200,100)).save(p)
            main(["--input",str(p),"--experiment","E02","--subject","a white cup","--dry-run"])
            with self.assertRaises(SystemExit):
                main(["--input",str(p),"--experiment","E02","--dry-run"])
            with self.assertRaises(SystemExit):
                main(["--input",str(p),"--experiment","E02","--subject","cup","--strength","0.65","--dry-run"])
    def test_offline_lcm_filename(self):
        pipe = Mock()
        load_lcm_adapter(pipe, True)
        pipe.load_lora_weights.assert_called_once_with(
            "latent-consistency/lcm-lora-sdv1-5",
            weight_name="pytorch_lora_weights.safetensors",
            local_files_only=True, use_safetensors=True)
    def test_partial_results(self):
        rows = [{"file":"valid.png","status":"success"},
                {"file":"","status":"safety_rejected"}]
        self.assertEqual(result_counts(rows), {"success":1,"numerical_error":0,
                                              "safety_rejected":1,"safety_unavailable":0})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"review.csv"
            write_review(p,rows)
            self.assertEqual(p.read_text().splitlines()[1], "valid.png,,,,,")
            self.assertEqual(len(p.read_text().splitlines()),2)
    def test_precision(self):
        self.assertEqual(compute_precision("mps","auto"),"fp32")
        self.assertEqual(compute_precision("cuda","auto"),"fp16")
        self.assertEqual(compute_precision("mps","fp16"),"fp16")
        with self.assertRaises(ValueError):
            compute_precision("cpu","fp16")
    def test_classification(self):
        self.assertEqual(classify_result([False]),"success")
        self.assertEqual(classify_result([True]),"safety_rejected")
        self.assertEqual(classify_result(None),"safety_unavailable")
        self.assertEqual(classify_result([None]),"safety_unavailable")
        self.assertEqual(classify_result([False], numerical_fault=True),"numerical_error")
        self.assertEqual(classify_result([True], numerical_fault=True),"numerical_error")
    def test_finite_guard(self):
        class FakeTensor:
            def __init__(self, value): self.value=value
            def all(self): return self
            def item(self): return self.value
        class FakeTorch:
            def isfinite(self, tensor): return FakeTensor(tensor)
        assert_finite(FakeTorch(), True, "test")
        with self.assertRaisesRegex(NumericalError, "test"):
            assert_finite(FakeTorch(), False, "test")
    def test_sheet(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"sheet.png"
            contact_sheet([(Image.new("RGB",(20,20)), "A")]*4,p)
            with Image.open(p) as result:
                self.assertEqual(result.size,(960,710))
    def test_dry_run(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"image.png"
            Image.new("RGB",(200,100)).save(p)
            main(["--input",str(p),"--dry-run"])

if __name__ == "__main__":
    unittest.main()
