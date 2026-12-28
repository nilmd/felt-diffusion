"""Single-device educational SD1.5 style-LoRA training (unpaired illustrations).
No upload, no external inference API. CUDA or experimental Mac MPS, FP32.
"""
import argparse
import csv
import gc
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

from .benchmark import MODEL, choose_device, synchronize
from .dataset import TRIGGER

def training_rows(root):
    manifest=json.loads((root/"dataset_manifest.json").read_text(encoding="utf-8"))
    rows=[]
    for sample in manifest["samples"]:
        if sample["split"]!="train":
            continue
        file=(root/sample["processed_file"]).resolve()
        if file.parent!=(root/"train").resolve() or not file.is_file():
            raise ValueError(f"Invalid training path: {sample['id']}")
        if hashlib.sha256(file.read_bytes()).hexdigest()!=sample["processed_sha256"]:
            raise ValueError(f"Prepared data modified: {sample['id']}")
        if not sample["caption"].startswith(TRIGGER+","):
            raise ValueError(f"Caption trigger missing: {sample['id']}")
        rows.append((file,sample["caption"]))
    if not rows:
        raise ValueError("No approved training samples.")
    return rows

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=Path("datasets/felt_v1/prepared"))
    p.add_argument("--out",type=Path,default=Path("models/felt_style_v1"))
    p.add_argument("--device",choices=["auto","mps","cuda"],default="auto")
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--resolution",type=int,choices=[256,512],default=512,
                   help="256 is only for a smoke test; 512 is the target training resolution")
    p.add_argument("--max-train",type=int,help="Limit approved training samples for a smoke test")
    p.add_argument("--checkpoint-every",type=int,default=100)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--offline",action="store_true",help="Require full precision training weights already cached")
    p.add_argument("--dry-run",action="store_true",help="Check approved data and settings without loading ML libraries")
    return p

def main(argv=None):
    a=parser().parse_args(argv)
    if a.steps<1 or a.rank<1 or a.lr<=0 or a.checkpoint_every<1 or (a.max_train is not None and a.max_train<1):
        raise SystemExit("Training steps, rank, learning rate, checkpoint interval and optional sample limit must be positive.")
    rows=training_rows(a.dataset)
    rng=random.Random(a.seed)
    if a.max_train is not None:
        rows=rng.sample(rows,min(a.max_train,len(rows)))
    info={"model":MODEL,"train_samples":len(rows),"trigger":TRIGGER,"resolution":a.resolution,
          "steps":a.steps,"rank":a.rank,"lr":a.lr,"seed":a.seed,
          "batch_size":1,"weights_variant":"full precision","precision":"fp32",
          "dataset_manifest_sha256":hashlib.sha256((a.dataset/"dataset_manifest.json").read_bytes()).hexdigest()}
    print(json.dumps(info,indent=2),flush=True)
    if a.dry_run:
        return

    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler, StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from transformers import CLIPTokenizer, CLIPTextModel
    from peft import LoraConfig, get_peft_model_state_dict

    device=choose_device(torch,a.device)
    if a.out.exists():
        raise FileExistsError("Output directory exists. Choose a new --out; no checkpoints will be overwritten.")
    a.out.mkdir(parents=True)
    info.update(device=device,versions={k:version(k) for k in ("torch","diffusers","transformers","peft")},
                started_utc=datetime.now(timezone.utc).isoformat(),status="started")
    def save_manifest():
        (a.out/"training_manifest.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    save_manifest()
    torch.manual_seed(a.seed)
    # No FP16 checkpoint reused here: the training baseline uses FP32 source weights.
    common={"local_files_only":a.offline}
    def clear_device_cache():
        gc.collect()
        if device=="mps": torch.mps.empty_cache()
        elif device=="cuda": torch.cuda.empty_cache()
    try:
        # Cache the frozen VAE/CLIP representations so these networks do not use
        # accelerator memory during UNet backpropagation.
        print("Caching image latents and caption embeddings.",flush=True)
        tokenizer=CLIPTokenizer.from_pretrained(MODEL,subfolder="tokenizer",**common)
        vae=AutoencoderKL.from_pretrained(MODEL,subfolder="vae",torch_dtype=torch.float32,use_safetensors=True,**common).to(device)
        text_encoder=CLIPTextModel.from_pretrained(MODEL,subfolder="text_encoder",torch_dtype=torch.float32,use_safetensors=True,**common).to(device)
        vae.requires_grad_(False).eval(); text_encoder.requires_grad_(False).eval()
        cache=[]
        with torch.no_grad():
            for i,(path,caption) in enumerate(rows):
                tokens=tokenizer(caption,truncation=False,return_tensors="pt").input_ids
                if tokens.shape[1]>tokenizer.model_max_length:
                    raise ValueError(f"Caption too long: {path.name}")
                tokens=tokenizer(caption,padding="max_length",max_length=tokenizer.model_max_length,
                                 truncation=True,return_tensors="pt").input_ids.to(device)
                with Image.open(path) as raw:
                    rgb=raw.convert("RGB").resize((a.resolution,a.resolution),Image.Resampling.LANCZOS)
                    pixels=torch.from_numpy(np.array(rgb,dtype=np.float32)/127.5-1.0).permute(2,0,1).unsqueeze(0).to(device)
                # Fixed posterior mean per image: reproducible cached training target.
                latents=(vae.encode(pixels).latent_dist.mode()*vae.config.scaling_factor).detach().cpu()
                embeds=text_encoder(tokens)[0].detach().cpu()
                if not torch.isfinite(latents).all().item() or not torch.isfinite(embeds).all().item():
                    raise RuntimeError(f"Nonfinite encoding for {path.name}")
                cache.append((latents,embeds))
                print(f"Cached {i+1}/{len(rows)}",flush=True)
        del vae,text_encoder,pixels,tokens,latents,embeds
        clear_device_cache()

        print("Loading frozen UNet and adding a rank-limited style adapter.",flush=True)
        scheduler=DDPMScheduler.from_pretrained(MODEL,subfolder="scheduler",**common)
        unet=UNet2DConditionModel.from_pretrained(MODEL,subfolder="unet",torch_dtype=torch.float32,use_safetensors=True,**common)
        unet.requires_grad_(False)
        unet.add_adapter(LoraConfig(r=a.rank,lora_alpha=a.rank,init_lora_weights="gaussian",
                                    target_modules=["to_k","to_q","to_v","to_out.0"]))
        unet.to(device).train()
        unet.enable_gradient_checkpointing()
        if device=="mps":
            unet.set_attention_slice("auto")
        trainable=[param for param in unet.parameters() if param.requires_grad]
        if not trainable:
            raise RuntimeError("No trainable adapter parameters.")
        info["trainable_parameters"]=sum(p.numel() for p in trainable)
        info["total_unet_parameters"]=sum(p.numel() for p in unet.parameters())
        save_manifest()
        optimizer=torch.optim.AdamW(trainable,lr=a.lr)
        def checkpoint(destination):
            destination.mkdir()
            state=convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
            StableDiffusionPipeline.save_lora_weights(save_directory=str(destination),unet_lora_layers=state,safe_serialization=True)
        with (a.out/"loss.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f);writer.writerow(["step","loss","seconds"])
            indices=list(range(len(cache)))
            rng.shuffle(indices)
            for step in range(1,a.steps+1):
                started=time.perf_counter()
                if step>1 and (step-1)%len(indices)==0:
                    rng.shuffle(indices)
                z,e=cache[indices[(step-1)%len(indices)]]
                z=z.to(device); e=e.to(device)
                noise=torch.randn_like(z)
                t=torch.randint(0,scheduler.config.num_train_timesteps,(1,),device=device).long()
                noisy=scheduler.add_noise(z,noise,t)
                target=(scheduler.get_velocity(z,noise,t) if scheduler.config.prediction_type=="v_prediction" else noise)
                if scheduler.config.prediction_type not in ("epsilon","v_prediction"):
                    raise ValueError(f"Unsupported prediction type: {scheduler.config.prediction_type}")
                optimizer.zero_grad(set_to_none=True)
                pred=unet(noisy,t,encoder_hidden_states=e).sample
                loss=F.mse_loss(pred.float(),target.float())
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Nonfinite loss at step {step}")
                loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(trainable,1.0)
                if not torch.isfinite(norm).item():
                    raise RuntimeError(f"Nonfinite gradient norm at step {step}")
                optimizer.step()
                synchronize(torch,device)
                sec=time.perf_counter()-started
                writer.writerow([step,float(loss.detach().item()),round(sec,3)]);f.flush()
                if step==1 or step%10==0 or step==a.steps:
                    print(f"step {step}/{a.steps} loss={loss.item():.4f} time={sec:.2f}s",flush=True)
                if step%a.checkpoint_every==0 and step!=a.steps:
                    checkpoint(a.out/f"step_{step:06d}")
                info["completed_steps"]=step
        checkpoint(a.out/"final")
        info["status"]="complete"
        print(f"Adapter saved in {a.out/'final'}",flush=True)
    except Exception as exc:
        info.update(status="failed",error_type=type(exc).__name__,error_detail=str(exc))
        raise
    finally:
        save_manifest()

if __name__=="__main__":
    main()
