import csv
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from feltdiffusion.dataset import init_dataset, checked_rows, build_dataset
from feltdiffusion.train_lora import training_rows

class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.file=init_dataset(self.root)
        with self.file.open(newline="",encoding="utf-8") as f:
            r=csv.DictReader(f); self.fields=r.fieldnames; self.rows=list(r)
    def tearDown(self):
        self.temp.cleanup()
    def write(self):
        with self.file.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=self.fields); w.writeheader(); w.writerows(self.rows)
    def approve(self,split,color):
        row=next(row for row in self.rows if row["split"]==split and row["review_status"]=="pending")
        row.update(review_status="approved",source_type="own_original",source_uri="local test fixture",
                   rights_evidence="Synthetic test fixture, not a training illustration")
        Image.new("RGB",(300,300),color).save(self.root/"raw"/row["filename"])
        return row
    def test_plan_and_pending(self):
        self.assertEqual(len(self.rows),48)
        self.assertEqual(sum(r["split"]=="train" for r in self.rows),40)
        with self.assertRaises(ValueError): checked_rows(self.root,1,1)
        with self.assertRaises(FileExistsError): init_dataset(self.root)
    def test_build_and_hash_validation(self):
        self.approve("train","red"); self.approve("validation","blue"); self.write()
        dest=build_dataset(self.root,1,1)
        rows=training_rows(dest)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0][0].parent.name,"train")
        self.assertTrue(rows[0][1].startswith("feltdoodle,"))
        with Image.open(rows[0][0]) as im:
            self.assertEqual(im.size,(512,512))
        rows[0][0].write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError,"modified"): training_rows(dest)
    def test_group_leakage(self):
        a=self.approve("train","red"); b=self.approve("validation","blue")
        b["group"]=a["group"]; self.write()
        with self.assertRaisesRegex(ValueError,"leakage"): checked_rows(self.root,1,1)
    def test_duplicate(self):
        self.approve("train","red"); self.approve("validation","red"); self.write()
        with self.assertRaisesRegex(ValueError,"Identical"): checked_rows(self.root,1,1)
    def test_missing_rights(self):
        a=self.approve("train","red"); self.approve("validation","blue")
        a["rights_evidence"]=""; self.write()
        with self.assertRaisesRegex(ValueError,"rights"): checked_rows(self.root,1,1)

if __name__=="__main__":
    unittest.main()
