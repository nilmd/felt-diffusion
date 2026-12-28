from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

def prepare(path: Path, size: int = 512, foreground: bool = False) -> Image.Image:
    """Normalize on white; optionally crop a transparent foreground to 72% of canvas."""
    with Image.open(path) as raw:
        img = ImageOps.exif_transpose(raw).convert("RGBA")
        if foreground:
            alpha = img.getchannel("A")
            if alpha.getextrema()[0] == 255:
                raise ValueError("Foreground input must have a transparent background (RGBA PNG).")
            bbox = alpha.point(lambda value: 255 if value >= 16 else 0).getbbox()
            if bbox is None:
                raise ValueError("Foreground input has no visible subject.")
            img = img.crop(bbox)
            side = max(1, round(size * 0.72))
            img = ImageOps.contain(img, (side, side), method=Image.Resampling.LANCZOS)
        else:
            img.thumbnail((size, size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (size, size), "white")
        canvas.paste(img, ((size-img.width)//2, (size-img.height)//2), img)
    return canvas

def contact_sheet(items, output: Path, tile=320):
    """items: iterable of (image, label). Save a simple, readable comparison."""
    items = list(items)
    cols = min(3, len(items))
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols*tile, rows*(tile+35)), "#f4f4f4")
    draw = ImageDraw.Draw(sheet)
    for i, (img, label) in enumerate(items):
        x, y = (i%cols)*tile, (i//cols)*(tile+35)
        thumb = ImageOps.contain(img.convert("RGB"), (tile-12, tile-12))
        sheet.paste(thumb, (x+(tile-thumb.width)//2, y+(tile-thumb.height)//2))
        draw.text((x+8, y+tile+6), label, fill="#222222")
    sheet.save(output)
