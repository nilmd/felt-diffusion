"""Initialize and validate a private, provenance-aware style dataset."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from PIL import Image
from .images import prepare

TRIGGER = "feltdoodle"
TEMPLATE = Path(__file__).resolve().parents[1] / "configs" / "dataset_plan.csv"
FIELDS = ["id","category","group","split","filename","caption","art_prompt",
          "source_type","source_uri","rights_evidence","review_status"]
SOURCE_TYPES = {"own_original","licensed_original","authorized_model_output"}
STYLE = ("A single small, colorful handmade felt-tip marker illustration. "
         "Authentic visible short overlapping water-based marker strokes, irregular ink coverage, "
         "simple flat organic shapes, bright ordinary marker colors, minimal details, "
         "clean pure white background, no scene, no shadows, no outline border, no typography. "
         "No photorealism, wax crayon, pencil, watercolor, vector art, gradients or 3D.")

def init_dataset(root, template=TEMPLATE):
    root.mkdir(parents=True, exist_ok=True)
    file = root/"manifest.csv"
    if file.exists():
        raise FileExistsError("Manifest already exists; not overwriting.")
    (root/"raw").mkdir(exist_ok=True)
    with template.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with file.open("x", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            subject=row["subject"]
            writer.writerow({**{k:row[k] for k in ("id","category","group","split")},
                             "filename":f'{row["id"]}.png',
                             "caption":f"{TRIGGER}, felt-tip marker illustration of {subject}, isolated on white",
                             "art_prompt":f"{STYLE} Subject: {subject}.",
                             "source_type":"","source_uri":"","rights_evidence":"","review_status":"pending"})
    print(f"Initialized {len(rows)} planned entries: {file}")
    return file

def checked_rows(root, min_train=32, min_validation=8):
    """Only manually approved rows are eligible, and never trust a filename to be a safe path."""
    file=root/"manifest.csv"
    with file.open(newline="", encoding="utf-8") as f:
        reader=csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Manifest columns are missing.")
        rows=list(reader)
    approved=[]
    ids=set(); groups={}; hashes=set(); seen_files=set()
    raw=(root/"raw").resolve()
    for row in rows:
        if row["review_status"].strip().lower() != "approved":
            continue
        ident=row["id"].strip()
        if not re.fullmatch(r"[a-zA-Z0-9_-]+",ident) or ident in ids:
            raise ValueError(f"Invalid or duplicate ID: {ident}")
        ids.add(ident)
        split=row["split"].strip()
        group=row["group"].strip()
        if split not in {"train","validation"} or not group or not row["category"].strip():
            raise ValueError(f"Invalid group, category or split for {ident}")
        if group in groups and groups[group]!=split:
            raise ValueError(f"Group leakage between splits: {group}")
        groups[group]=split
        if row["source_type"] not in SOURCE_TYPES or not row["rights_evidence"].strip() or not row["source_uri"].strip():
            raise ValueError(f"Missing approved provenance or training rights: {ident}")
        if not row["caption"].startswith(TRIGGER+","):
            raise ValueError(f"Missing consistent trigger in caption: {ident}")
        name=row["filename"].strip()
        if Path(name).name!=name or Path(name).suffix.lower() not in {".png",".jpg",".jpeg",".webp"}:
            raise ValueError(f"Invalid image filename: {ident}")
        image=(raw/name).resolve()
        if image.parent!=raw or image in seen_files:
            raise ValueError(f"Duplicate or escaping image path: {ident}")
        seen_files.add(image)
        if not image.is_file():
            raise FileNotFoundError(image)
        digest=hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in hashes:
            raise ValueError(f"Identical image bytes found: {ident}")
        hashes.add(digest)
        with Image.open(image) as im:
            if min(im.size)<256:
                raise ValueError(f"Image must be at least 256 pixels per side: {ident}")
            im.verify()
        approved.append(({**row,"id":ident,"split":split,"sha256":digest},image))
    counts=Counter(row["split"] for row,_ in approved)
    if counts["train"]<min_train or counts["validation"]<min_validation:
        raise ValueError(f"Approved usable rows: {dict(counts)}; require train >= {min_train}, validation >= {min_validation}.")
    return approved

def build_dataset(root,min_train=32,min_validation=8):
    approved=checked_rows(root,min_train,min_validation)
    dest=root/"prepared"
    if dest.exists():
        raise FileExistsError("Prepared dataset already exists; preserve it or rename it before rebuilding.")
    for split in ("train","validation"):
        (dest/split).mkdir(parents=True)
    audit=[]
    normalized_hashes=set()
    try:
        for row,image in approved:
            split=row["split"]; name=row["id"]+".png"
            out=dest/split/name
            # Normalize orientation, resolution and white background; no random crop.
            prepare(image,512).save(out)
            digest=hashlib.sha256(out.read_bytes()).hexdigest()
            if digest in normalized_hashes:
                raise ValueError(f"Duplicate normalized image: {row['id']}")
            normalized_hashes.add(digest)
            audit.append({**row,"processed_file":f"{split}/{name}","processed_sha256":digest})
        for split in ("train","validation"):
            with (dest/split/"metadata.jsonl").open("w",encoding="utf-8") as f:
                for row in audit:
                    if row["split"]==split:
                        f.write(json.dumps({"file_name":row["id"]+".png","text":row["caption"]},ensure_ascii=False)+"\n")
        manifest={"schema_version":1,"trigger":TRIGGER,"resolution":512,
                  "counts":dict(Counter(r["split"] for r in audit)),"samples":audit}
        (dest/"dataset_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    except Exception:
        import shutil
        shutil.rmtree(dest)
        raise
    print(json.dumps(manifest["counts"],indent=2))
    print(f"Prepared dataset: {dest}")
    return dest

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["init","validate","build"])
    p.add_argument("--root",type=Path,default=Path("datasets/felt_v1"))
    p.add_argument("--min-train",type=int,default=32)
    p.add_argument("--min-validation",type=int,default=8)
    a=p.parse_args(argv)
    if a.min_train<1 or a.min_validation<1:
        p.error("Both split minimums must be positive.")
    try:
        if a.action=="init": init_dataset(a.root)
        elif a.action=="validate":
            print(dict(Counter(row["split"] for row,_ in checked_rows(a.root,a.min_train,a.min_validation))))
        else: build_dataset(a.root,a.min_train,a.min_validation)
    except (ValueError,OSError) as exc:
        p.exit(1,f"Dataset: {exc}\n")

if __name__=="__main__":
    main()
