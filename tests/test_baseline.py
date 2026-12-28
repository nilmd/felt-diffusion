import tempfile
import unittest
from pathlib import Path
from PIL import Image
from feltdiffusion.images import prepare, contact_sheet
from feltdiffusion.benchmark import plan, main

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
    def test_plan(self):
        self.assertEqual(len(plan("all")),4)
        self.assertEqual(len(plan("lcm")),2)
        self.assertTrue(all(x["steps"]==8 for x in plan("lcm")))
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
