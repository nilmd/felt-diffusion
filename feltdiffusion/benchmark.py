"""E01: paired image-to-image baseline using SD1.5 with DDIM and LCM-LoRA."""
import argparse
import csv
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

from .images import prepare, contact_sheet
from .style import PROMPT, NEGATIVE

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LCM = "latent-consistency/lcm-lora-sdv1-5"

def plan(mode):
    rows = []
    if mode in ("all", "standard"):
        rows.extend({"method":"ddim", "steps":24, "strength":s, "guidance":7.0} for s in (0.65, 0.85))
    if mode in ("all", "lcm"):
        rows.extend({"method":"lcm", "steps":8, "strength":s, "guidance":1.0} for s in (0.65, 0.85))
    return rows

def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Local photo (JPG, PNG, WEBP)")
    p.add_argument("--mode", choices=["all","standard","lcm"], default="all")
    p.add_argument("--device", choices=["auto","cuda","mps","cpu"], default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeat", type=int, default=1, choices=range(1,6))
    p.add_argument("--offline", action="store_true", help="Use cached weights only")
    p.add_argument("--allow-cpu", action="store_true", help="Explicit consent to very slow CPU inference")
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--dry-run", action="store_true", help="Prepare photo, print plan, never load weights")
    return p

def choose_device(torch, requested, allow_cpu=False):
    available = {"cuda":torch.cuda.is_available(), "mps":torch.backends.mps.is_available(), "cpu":True}
    device = next(k for k in ("cuda","mps","cpu") if available[k]) if requested=="auto" else requested
    if not available[device]:
        raise RuntimeError(f"Device {device} unavailable. Run python -m feltdiffusion.doctor.")
    if device == "cpu" and not allow_cpu:
        raise RuntimeError("CPU only: stop to avoid a very slow run. Use --allow-cpu if intentional.")
    return device

def synchronize(torch, device):
    if device=="mps": torch.mps.synchronize()
    elif device=="cuda": torch.cuda.synchronize()

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def main(argv=None):
    args = parser().parse_args(argv)
    if not args.input.is_file():
        raise SystemExit(f"Input not found: {args.input}")
    img = prepare(args.input)
    schedule = plan(args.mode)
    if args.dry_run:
        print(json.dumps({"input_size":img.size, "cases":schedule, "seed":args.seed, "repeat":args.repeat}, indent=2))
        return
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler, LCMScheduler
    device = choose_device(torch, args.device, args.allow_cpu)
    dtype = torch.float32 if device=="cpu" else torch.float16
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder = args.out / f"E01_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    img.save(folder/"input.png")
    meta = {"experiment":"E01", "started_utc":stamp, "input_sha256":hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "model":MODEL, "lcm_adapter":LCM, "model_revision":"main (not pinned yet)",
            "device":device, "dtype":str(dtype), "platform":platform.platform(), "architecture":platform.machine(),
            "versions":{k:version(k) for k in ("torch","diffusers","transformers","peft","accelerate","Pillow")},
            "resolution":[512,512], "prompt":PROMPT, "negative_prompt_ddim":NEGATIVE,
            "seed":args.seed, "repeat":args.repeat, "cases":schedule, "status":"started"}
    write_json(folder/"manifest.json", meta)
    result_rows, sheet = [], [(img,"Input")]
    print(f"Output directory: {folder}", flush=True)
    try:
        print(f"Loading {MODEL} on {device}; first run downloads several GB.", flush=True)
        start = time.perf_counter()
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            MODEL, torch_dtype=dtype, use_safetensors=True,
            local_files_only=args.offline,
            **({"variant":"fp16"} if dtype==torch.float16 else {})).to(device)
        if device == "mps":
            pipe.enable_attention_slicing()
        synchronize(torch, device)
        meta["model_load_seconds"] = round(time.perf_counter()-start, 3)
        scheduler_config = pipe.scheduler.config
        meta["prompt_token_count"] = len(pipe.tokenizer(PROMPT, truncation=False).input_ids)
        meta["prompt_max_tokens"] = pipe.tokenizer.model_max_length
        if meta["prompt_token_count"] > meta["prompt_max_tokens"]:
            print("Warning: prompt exceeds the encoder context; truncation expected.")
        current = None
        for case in schedule:
            if current != case["method"]:
                current = case["method"]
                if current=="ddim":
                    pipe.scheduler = DDIMScheduler.from_config(scheduler_config)
                else:
                    start = time.perf_counter()
                    pipe.load_lora_weights(LCM, local_files_only=args.offline, use_safetensors=True)
                    pipe.scheduler = LCMScheduler.from_config(scheduler_config)
                    synchronize(torch, device)
                    meta["adapter_load_seconds"] = round(time.perf_counter()-start, 3)
            for rep in range(args.repeat):
                name = f'{current}_s{case["strength"]:.2f}_r{rep+1}'
                calls = []
                def on_step(_pipe, index, _timestep, tensors):
                    calls.append(index)
                    return tensors
                kwargs = dict(prompt=PROMPT, image=img, strength=case["strength"],
                    num_inference_steps=case["steps"], guidance_scale=case["guidance"],
                    generator=torch.Generator(device="cpu").manual_seed(args.seed),
                    callback_on_step_end=on_step)
                if current == "ddim": kwargs["negative_prompt"] = NEGATIVE
                synchronize(torch, device)
                start = time.perf_counter()
                print(f"Running {name}", flush=True)
                with torch.inference_mode():
                    output = pipe(**kwargs)
                synchronize(torch, device)
                elapsed = round(time.perf_counter()-start, 3)
                flagged = bool(output.nsfw_content_detected and output.nsfw_content_detected[0])
                if not flagged:
                    image = output.images[0].convert("RGB")
                    image.save(folder/f"{name}.png")
                    sheet.append((image, f"{current.upper()} {case['strength']:.2f} {elapsed:.1f}s"))
                row = {"file":"" if flagged else f"{name}.png", **case, "actual_steps":len(calls),
                       "seed":args.seed, "repeat":rep+1, "seconds":elapsed, "safety_flag":flagged}
                result_rows.append(row)
                with (folder/"metrics.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerows(result_rows)
                contact_sheet(sheet, folder/"comparison.png")
                print(row, flush=True)
        meta["status"] = "complete"
    except Exception as exc:
        meta["status"] = "failed"
        meta["error_type"] = type(exc).__name__
        raise
    finally:
        write_json(folder/"manifest.json", meta)
    with (folder/"review.csv").open("w", newline="", encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["file","style_1_5","fidelity_1_5","background_1_5","thumbnail_1_5","notes"])
        writer.writerows([[row["file"],"","","","",""] for row in result_rows if row["file"]])
    print(f"Done: {folder/'comparison.png'}")

if __name__ == "__main__":
    main()
