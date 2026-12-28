"""E01/E02/E02FG: SD1.5 image-to-image experiments using DDIM and LCM-LoRA."""
import argparse
import csv
import hashlib
import json
import platform
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

from .images import prepare, contact_sheet
from .style import PROMPT, NEGATIVE, subject_prompt

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LCM = "latent-consistency/lcm-lora-sdv1-5"
LCM_WEIGHT_NAME = "pytorch_lora_weights.safetensors"

def plan(mode, strength=None, experiment="E01"):
    """Keep the original E01 matrix, and group E02 by scheduler to avoid reloading."""
    if experiment not in ("E01", "E02", "E02FG"):
        raise ValueError(f"Unknown experiment: {experiment}")
    rows = []
    methods = []
    if mode in ("all", "standard"):
        methods.append(("ddim", 24, 7.0))
    if mode in ("all", "lcm"):
        methods.append(("lcm", 8, 1.0))
    if experiment == "E01":
        profiles = (("base", 0.65), ("base", 0.85))
    elif experiment == "E02":
        profiles = (("base", 0.85), ("subject", 0.85), ("subject", 0.95))
    else:
        profiles = (("subject", 0.65), ("subject", 0.85))
    for method, steps, guidance in methods:
        for profile, value in profiles:
            rows.append({"method":method, "steps":steps, "strength":value,
                         "guidance":guidance, "prompt_profile":profile})
    return rows if strength is None else [row for row in rows if row["strength"] == strength]

def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Local photo (JPG, PNG, WEBP)")
    p.add_argument("--mode", choices=["all","standard","lcm"], default="all")
    p.add_argument("--device", choices=["auto","cuda","mps","cpu"], default="auto")
    p.add_argument("--experiment", choices=["E01","E02","E02FG"], default="E01")
    p.add_argument("--foreground", action="store_true", help="Crop and center transparent subject at 72% canvas extent")
    p.add_argument("--subject", help="Short factual description for subject-anchored experiments")
    p.add_argument("--strength", type=float, choices=[0.65, 0.85, 0.95], help="Run just one strength")
    p.add_argument("--precision", choices=["auto","fp32","fp16"], default="auto",
                   help="Compute precision: auto uses fp32 on MPS/CPU and fp16 on CUDA")
    p.add_argument("--diagnostics", action="store_true", help="Check finite tensors; adds GPU synchronization overhead")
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

def compute_precision(device, requested):
    if requested == "auto":
        return "fp16" if device == "cuda" else "fp32"
    if device == "cpu" and requested == "fp16":
        raise ValueError("CPU fp16 is not supported by this benchmark")
    return requested

class NumericalError(RuntimeError):
    """Invalid numerical output. Never export an image from this case."""

def assert_finite(torch, tensor, stage):
    if not bool(torch.isfinite(tensor).all().item()):
        raise NumericalError(f"Non-finite values detected: {stage}")

def classify_result(safety_flags, numerical_fault=False):
    """Fail closed: only a valid image with a negative safety decision is accepted."""
    if numerical_fault:
        return "numerical_error"
    if safety_flags is None or len(safety_flags) != 1 or safety_flags[0] is None:
        return "safety_unavailable"
    if bool(safety_flags[0]):
        return "safety_rejected"
    return "success"

def load_lcm_adapter(pipe, offline):
    """Use the exact published safetensors filename; offline cannot list Hub files."""
    pipe.load_lora_weights(LCM, weight_name=LCM_WEIGHT_NAME,
                           local_files_only=offline, use_safetensors=True)

def result_counts(rows):
    return {status: sum(row["status"] == status for row in rows)
            for status in ("success","numerical_error","safety_rejected","safety_unavailable")}

def write_review(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["file","style_1_5","fidelity_1_5","background_1_5","thumbnail_1_5","notes"])
        writer.writerows([[row["file"],"","","","",""] for row in rows if row["file"]])

def synchronize(torch, device):
    if device=="mps": torch.mps.synchronize()
    elif device=="cuda": torch.cuda.synchronize()

def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def main(argv=None):
    args = parser().parse_args(argv)
    if args.experiment != "E01" and not args.subject:
        raise SystemExit("This experiment requires --subject with a short description of the photo's subject.")
    if args.experiment == "E02FG" and not args.foreground:
        raise SystemExit("E02FG requires --foreground and a transparent subject PNG.")
    if args.experiment == "E01" and args.subject is not None:
        raise SystemExit("--subject is only used in E02 and E02FG.")
    prompts = {"base": PROMPT}
    if args.experiment != "E01":
        try:
            prompts["subject"] = subject_prompt(args.subject)
        except ValueError as exc:
            raise SystemExit(str(exc))
    if not args.input.is_file():
        raise SystemExit(f"Input not found: {args.input}")
    try:
        img = prepare(args.input, foreground=args.foreground)
    except ValueError as exc:
        raise SystemExit(str(exc))
    schedule = plan(args.mode, args.strength, args.experiment)
    if not schedule:
        raise SystemExit("No cases match the selected experiment and strength.")
    if args.dry_run:
        print(json.dumps({"experiment":args.experiment, "input_size":img.size, "cases":schedule, "prompts":prompts, "seed":args.seed, "repeat":args.repeat, "precision":args.precision, "diagnostics":args.diagnostics, "foreground":args.foreground}, indent=2))
        return
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler, LCMScheduler
    device = choose_device(torch, args.device, args.allow_cpu)
    precision = compute_precision(device, args.precision)
    dtype = torch.float32 if precision=="fp32" else torch.float16
    # Keep the already downloaded fp16 checkpoint on accelerated devices;
    # inference dtype is independent of the checkpoint's stored precision.
    weight_variant = "fp16" if device != "cpu" else None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder = args.out / f"{args.experiment}_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    img.save(folder/"input.png")
    meta = {"experiment":args.experiment, "started_utc":stamp, "input_sha256":hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "model":MODEL, "lcm_adapter":LCM, "lcm_weight_name":LCM_WEIGHT_NAME, "model_revision":"main (not pinned yet)",
            "device":device, "dtype":str(dtype), "precision":precision, "weights_variant":weight_variant,
            "diagnostics":args.diagnostics, "foreground":args.foreground, "foreground_fill":0.72 if args.foreground else None, "platform":platform.platform(), "architecture":platform.machine(),
            "versions":{k:version(k) for k in ("torch","diffusers","transformers","peft","accelerate","Pillow")},
            "resolution":[512,512], "prompt":PROMPT, "prompt_profiles":prompts, "negative_prompt_ddim":NEGATIVE,
            "seed":args.seed, "repeat":args.repeat, "cases":schedule, "status":"started"}
    write_json(folder/"manifest.json", meta)
    result_rows, sheet = [], [(img,"Input")]
    diagnostic_hooks = []
    print(f"Output directory: {folder}", flush=True)
    try:
        print(f"Loading {MODEL} on {device} / {precision}; first run downloads several GB.", flush=True)
        start = time.perf_counter()
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            MODEL, torch_dtype=dtype, use_safetensors=True,
            local_files_only=args.offline,
            **({"variant":weight_variant} if weight_variant else {})).to(device)
        if pipe.safety_checker is None or pipe.feature_extractor is None:
            raise RuntimeError("The pipeline safety checker is unavailable; stopping without generation.")
        if args.diagnostics:
            def finite_hook(stage):
                def hook(_module, _inputs, tensor):
                    assert_finite(torch, tensor, stage)
                return hook
            diagnostic_hooks.append(pipe.vae.encoder.register_forward_hook(finite_hook("vae_encoder")))
            diagnostic_hooks.append(pipe.vae.decoder.register_forward_hook(finite_hook("vae_decoder")))
        if device == "mps":
            pipe.enable_attention_slicing()
        synchronize(torch, device)
        meta["model_load_seconds"] = round(time.perf_counter()-start, 3)
        scheduler_config = pipe.scheduler.config
        meta["prompt_token_counts"] = {name:len(pipe.tokenizer(prompt, truncation=False).input_ids)
                                       for name, prompt in prompts.items()}
        meta["prompt_token_count"] = meta["prompt_token_counts"]["base"]
        meta["prompt_max_tokens"] = pipe.tokenizer.model_max_length
        if any(count > meta["prompt_max_tokens"] for count in meta["prompt_token_counts"].values()):
            raise ValueError("A prompt exceeds the text encoder context; use a shorter subject description.")
        current = None
        for case in schedule:
            if current != case["method"]:
                current = case["method"]
                if current=="ddim":
                    pipe.scheduler = DDIMScheduler.from_config(scheduler_config)
                else:
                    start = time.perf_counter()
                    load_lcm_adapter(pipe, args.offline)
                    pipe.scheduler = LCMScheduler.from_config(scheduler_config)
                    synchronize(torch, device)
                    meta["adapter_load_seconds"] = round(time.perf_counter()-start, 3)
            for rep in range(args.repeat):
                profile = case["prompt_profile"]
                label = current.upper() if args.experiment == "E01" else f"{current.upper()} {profile}"
                name = f'{current}_s{case["strength"]:.2f}_r{rep+1}' if args.experiment == "E01" else f'{current}_{profile}_s{case["strength"]:.2f}_r{rep+1}'
                calls = []
                def on_step(_pipe, index, _timestep, tensors):
                    calls.append(index)
                    if args.diagnostics:
                        assert_finite(torch, tensors["latents"], f"denoising_step_{index+1}")
                    return tensors
                kwargs = dict(prompt=prompts[profile], image=img, strength=case["strength"],
                    num_inference_steps=case["steps"], guidance_scale=case["guidance"],
                    generator=torch.Generator(device="cpu").manual_seed(args.seed),
                    callback_on_step_end=on_step,
                    callback_on_step_end_tensor_inputs=["latents"])
                if current == "ddim": kwargs["negative_prompt"] = NEGATIVE
                synchronize(torch, device)
                start = time.perf_counter()
                print(f"Running {name}", flush=True)
                status, flagged, detail = "numerical_error", None, ""
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", RuntimeWarning)
                        with torch.inference_mode():
                            output = pipe(**kwargs)
                    numeric_warnings = [str(w.message) for w in caught
                                        if issubclass(w.category, RuntimeWarning)
                                        and ("invalid value" in str(w.message) or "overflow" in str(w.message))]
                    for w in caught:
                        print(f"{w.category.__name__}: {w.message}", flush=True)
                    flags = output.nsfw_content_detected
                    flagged = bool(flags[0]) if flags is not None and len(flags)==1 and flags[0] is not None else None
                    status = classify_result(flags, numerical_fault=bool(numeric_warnings))
                    detail = "; ".join(numeric_warnings)
                except NumericalError as exc:
                    detail = str(exc)
                synchronize(torch, device)
                elapsed = round(time.perf_counter()-start, 3)
                filename = ""
                if status == "success":
                    image = output.images[0].convert("RGB")
                    filename = f"{name}.png"
                    image.save(folder/filename)
                    sheet.append((image, f"{label} {case['strength']:.2f} {elapsed:.1f}s"))
                else:
                    # Do not export rejected, unvalidated, or numerically invalid image data.
                    from PIL import Image, ImageDraw
                    placeholder = Image.new("RGB", img.size, "#f0f0f0")
                    draw = ImageDraw.Draw(placeholder)
                    draw.text((20, 20), status, fill="#333333")
                    sheet.append((placeholder, f"{label} {case['strength']:.2f} {elapsed:.1f}s"))
                row = {"file":filename, **case, "actual_steps":len(calls),
                       "seed":args.seed, "repeat":rep+1, "seconds":elapsed,
                       "safety_flag":flagged, "status":status, "detail":detail,
                       "precision":precision, "diagnostics":args.diagnostics}
                result_rows.append(row)
                with (folder/"metrics.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerows(result_rows)
                contact_sheet(sheet, folder/"comparison.png")
                print(row, flush=True)
        meta["status"] = "complete" if result_counts(result_rows)["success"] == len(schedule)*args.repeat else "completed_with_unsuccessful_cases"
    except Exception as exc:
        meta["status"] = "failed"
        meta["error_type"] = type(exc).__name__
        meta["error_detail"] = str(exc)
        raise
    finally:
        for hook in diagnostic_hooks:
            hook.remove()
        meta["result_counts"] = result_counts(result_rows)
        meta["planned_cases"] = len(schedule)*args.repeat
        meta["recorded_cases"] = len(result_rows)
        write_json(folder/"manifest.json", meta)
        write_review(folder/"review.csv", result_rows)
    print(f"Done: {folder/'comparison.png'}")

if __name__ == "__main__":
    main()
