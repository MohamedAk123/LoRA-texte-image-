"""Single-GPU LoRA training; frozen SD 1.5 components and auditable checkpoints."""
import argparse
import gc
import importlib.metadata
import re
import time
from pathlib import Path

from .common import read_json, read_jsonl, sha256, write_json
from .data import verify_dataset


def resolve_revision(model_id, revision):
    # A fixed commit is already immutable; do not query the Hub unnecessarily.
    if re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        return revision.lower()
    from huggingface_hub import model_info
    return model_info(model_id, revision=revision).sha


def progress_line(rank, step, total, loss, elapsed):
    seconds_per_step = elapsed / step
    remaining_minutes = (total - step) * seconds_per_step / 60
    return (f"r={rank} step={step}/{total} loss={loss:.5f} | "
            f"{seconds_per_step:.2f} s/étape | reste estimé {remaining_minutes:.1f} min pour ce rang")


def validate_config(config, ranks, checkpoints):
    if config["resolution"] != 512:
        raise ValueError("Ce projet utilise exclusivement la résolution 512 × 512.")
    if not ranks or any(type(rank) is not int or rank <= 0 for rank in ranks):
        raise ValueError("Les rangs doivent être des entiers positifs.")
    if not checkpoints or any(type(step) is not int or step <= 0 for step in checkpoints):
        raise ValueError("Les checkpoints doivent être des entiers positifs.")
    if config["batch_size"] < 1 or config["gradient_accumulation_steps"] < 1:
        raise ValueError("Batch et accumulation doivent être positifs.")
    if config["learning_rate"] <= 0:
        raise ValueError("Le taux d'apprentissage doit être positif.")
    price = config.get("gpu_hourly_price")
    if price is not None and (price < 0 or not config.get("currency")):
        raise ValueError("Renseigner un tarif positif ou nul et sa devise, ou laisser null.")


def train_rank(config, dataset, out, rank, checkpoints):
    print(f"Rang {rank} : chargement des bibliothèques ML…", flush=True)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from diffusers.training_utils import cast_training_params
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from PIL import Image
    from transformers import CLIPTextModel, CLIPTokenizer

    run = Path(out) / f"rank-{rank}"
    if run.exists():
        raise FileExistsError(f"Expérience déjà présente : {run}. Aucun écrasement ; choisir un autre --out.")
    accelerator = Accelerator(mixed_precision=config["mixed_precision"])
    if accelerator.num_processes != 1 or accelerator.device.type != "cuda":
        raise RuntimeError("Ce protocole attend un seul GPU CUDA (Colab).")
    set_seed(config["seed"])
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "no": torch.float32}[config["mixed_precision"]]
    device = accelerator.device
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    shared = {"revision": config["resolved_revision"]}
    model_id = config["model_id"]
    print(f"Rang {rank} : chargement du tokenizer, de l'encodeur texte et du VAE…", flush=True)
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer", **shared)
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", use_safetensors=True, **shared).to(device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", use_safetensors=True, **shared).to(device, dtype=torch.float32)
    scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler", **shared)
    text_encoder.requires_grad_(False).eval()
    vae.requires_grad_(False).eval()
    rows = read_jsonl(Path(dataset) / "train" / "metadata.jsonl")
    cached = []
    print(f"Rang {rank} : préparation en mémoire des {len(rows)} images d'entraînement…", flush=True)
    # Cache distributions, not sampled latents; new samples and noise at every step.
    with torch.no_grad():
        for row in rows:
            with Image.open(Path(dataset) / "train" / row["file_name"]) as image:
                array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1
            pixels = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)
            posterior = vae.encode(pixels).latent_dist
            tokens = tokenizer(row["text"], padding="max_length", truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt")
            if len(tokenizer(row["text"])["input_ids"]) > tokenizer.model_max_length:
                raise ValueError(f"Légende tronquée par CLIP : {row['id']}")
            embedding = text_encoder(tokens.input_ids.to(device))[0]
            cached.append((posterior.mean.cpu(), posterior.std.cpu(), embedding.cpu()))
    scaling_factor = vae.config.scaling_factor
    del vae, text_encoder, posterior, embedding, pixels
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Rang {rank} : chargement du UNet et création de la LoRA…", flush=True)
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", use_safetensors=True, **shared).to(device, dtype=dtype)
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    cast_training_params(unet, dtype=torch.float32)
    unet.enable_gradient_checkpointing()
    trainable = [parameter for parameter in unet.parameters() if parameter.requires_grad]
    trainable_count = sum(parameter.numel() for parameter in trainable)
    if not trainable or any("lora_" not in name for name, parameter in unet.named_parameters() if parameter.requires_grad):
        raise RuntimeError("Seuls les paramètres LoRA doivent être entraînables.")
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"])
    unet, optimizer = accelerator.prepare(unet, optimizer)
    unet.train()
    # Dedicated RNGs keep image choices and diffusion noise comparable across ranks.
    index_rng = torch.Generator().manual_seed(config["seed"] + 10)
    noise_rng = torch.Generator(device=device).manual_seed(config["seed"] + 20)
    run.mkdir(parents=True)
    write_json(run / "run_config.json", {**config, "rank": rank, "checkpoints": checkpoints, "trainable_parameters": trainable_count})
    accumulation = config["gradient_accumulation_steps"]
    log_path = run / "training.jsonl"
    setup_seconds = time.perf_counter() - started
    setup_peak_allocated = torch.cuda.max_memory_allocated()
    setup_peak_reserved = torch.cuda.max_memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    optimization_started = time.perf_counter()
    print(f"Rang {rank} : début du calcul GPU ; batch={config['batch_size']}, "
          f"accumulation={accumulation}, {max(checkpoints)} mises à jour.", flush=True)
    step, attempts, skipped_updates = 0, 0, 0
    import json
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        while step < max(checkpoints):
            attempts += 1
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accumulation):
                indices = torch.randint(len(cached), (config["batch_size"],), generator=index_rng).tolist()
                mean, std, embeddings = [torch.cat([cached[i][part] for i in indices]).to(device) for part in range(3)]
                latent_noise = torch.randn(mean.shape, generator=noise_rng, device=device, dtype=mean.dtype)
                latents = ((mean + std * latent_noise) * scaling_factor).to(dtype)
                noise = torch.randn(latents.shape, generator=noise_rng, device=device, dtype=dtype)
                timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (latents.shape[0],), generator=noise_rng, device=device).long()
                noisy_latents = scheduler.add_noise(latents, noise, timesteps)
                if scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif scheduler.config.prediction_type == "v_prediction":
                    target = scheduler.get_velocity(latents, noise, timesteps)
                else:
                    raise ValueError("Type de prédiction du scheduler non pris en charge.")
                with accelerator.autocast():
                    prediction = unet(noisy_latents, timesteps, encoder_hidden_states=embeddings.to(dtype)).sample
                    loss = F.mse_loss(prediction.float(), target.float())
                if not torch.isfinite(loss):
                    raise FloatingPointError("Loss non finie ; arrêter et examiner cette expérience.")
                accelerator.backward(loss / accumulation)
                step_loss += loss.detach().item() / accumulation
            accelerator.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            skipped = accelerator.optimizer_step_was_skipped
            if skipped:
                skipped_updates += 1
                log.write(json.dumps({"step": step, "attempt": attempts, "loss": step_loss, "optimizer_step_skipped": True}) + "\n")
                if skipped_updates > 100:
                    raise FloatingPointError("Trop de mises à jour ignorées par le scaler fp16 ; examiner la stabilité.")
                continue
            step += 1
            log.write(json.dumps({"step": step, "attempt": attempts, "loss": step_loss, "optimizer_step_skipped": False}) + "\n")
            if step % 25 == 0 or step == 1:
                print(progress_line(rank, step, max(checkpoints), step_loss,
                                    time.perf_counter() - optimization_started), flush=True)
            if step in checkpoints:
                checkpoint = run / f"step-{step:04d}"
                state = convert_state_dict_to_diffusers(get_peft_model_state_dict(accelerator.unwrap_model(unet)))
                StableDiffusionPipeline.save_lora_weights(checkpoint, unet_lora_layers=state, safe_serialization=True)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                price = config.get("gpu_hourly_price")
                write_json(checkpoint / "metrics.json", {
                    "rank": rank, "step": step, "loss": step_loss,
                    "elapsed_seconds_cumulative": elapsed, "gpu": torch.cuda.get_device_name(),
                    "setup_seconds": setup_seconds,
                    "training_seconds_cumulative": time.perf_counter() - optimization_started,
                    "peak_allocated_gib": max(setup_peak_allocated, torch.cuda.max_memory_allocated()) / 1024**3,
                    "peak_reserved_gib": max(setup_peak_reserved, torch.cuda.max_memory_reserved()) / 1024**3,
                    "training_peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                    "trainable_parameters": trainable_count,
                    "adapter_bytes": (checkpoint / "pytorch_lora_weights.safetensors").stat().st_size,
                    "image_presentations": attempts * config["batch_size"] * accumulation,
                    "optimizer_updates_skipped": skipped_updates,
                    "estimated_compute_cost": None if price is None else elapsed / 3600 * price,
                    "currency": config.get("currency"),
                    "note": "Temps cumulé incluant chargement/cache/sauvegardes. Adaptateur sauvegardé ; pas de reprise optimiseur."
                })
                print(f"Adaptateur sauvegardé : {checkpoint}", flush=True)
    accelerator.end_training()
    del unet, optimizer, cached, trainable
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.json")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--out", default="runs/study")
    parser.add_argument("--ranks", nargs="+", type=int)
    parser.add_argument("--checkpoints", nargs="+", type=int)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    ranks = sorted(set(args.ranks or config["ranks"]))
    checkpoints = sorted(set(args.checkpoints or config["checkpoints"]))
    validate_config(config, ranks, checkpoints)
    print("Vérification des données et de leur intégrité…", flush=True)
    info = verify_dataset(args.data)
    config["dataset_manifest_sha256"] = info["manifest_sha256"]
    config["dataset_info_sha256"] = sha256(Path(args.data) / "dataset_info.json")
    updates = len(ranks) * max(checkpoints)
    print(f"Plan : rangs {ranks}, checkpoints {checkpoints}, {updates} mises à jour au total, "
          f"{info['train_count']} images train ; test exclu.", flush=True)
    if args.plan_only:
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA indisponible. Ouvrir le notebook dans Google Colab et activer un GPU.")
    experiment_path = Path(args.out) / "experiment.json"
    if experiment_path.exists():
        existing = read_json(experiment_path)
        for key, value in config.items():
            if existing.get(key) != value:
                raise ValueError(f"Expérience existante incompatible ({key}) ; utiliser un autre --out.")
        config = existing
    else:
        print("Résolution de la révision du modèle…", flush=True)
        config["resolved_revision"] = resolve_revision(config["model_id"], config["revision"])
        config["versions"] = {name: importlib.metadata.version(name) for name in ("torch", "diffusers", "transformers", "peft", "accelerate")}
        write_json(experiment_path, config)
    for rank in ranks:
        train_rank(config, args.data, args.out, rank, checkpoints)


if __name__ == "__main__":
    main()
