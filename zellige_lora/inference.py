"""Paired baseline/LoRA generation using identical prompts and random seeds."""
import argparse
import json
import time
from pathlib import Path

from .common import read_json, read_jsonl, sha256, write_json, write_jsonl
from .data import verify_dataset


def load_pipeline(config):
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    if not torch.cuda.is_available():
        raise RuntimeError("La génération est prévue sur un GPU CUDA dans Colab.")
    pipeline = StableDiffusionPipeline.from_pretrained(
        config["model_id"], revision=config["resolved_revision"], torch_dtype=torch.float16,
        use_safetensors=True,
    )
    pipeline.scheduler = DPMSolverMultistepScheduler.from_config(pipeline.scheduler.config)
    if config.get('device_mode', 'offload') == 'cuda':
        # Keep PyTorch SDPA enabled; attention slicing would serialize attention.
        pipeline.to('cuda')
    else:
        pipeline.enable_attention_slicing()
        pipeline.enable_model_cpu_offload()
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def render(pipeline, prompt, seed, config):
    import torch
    started = time.perf_counter()
    result = pipeline(
        prompt, generator=torch.Generator(device="cuda").manual_seed(int(seed)),
        num_inference_steps=config["inference_steps"], guidance_scale=config["guidance_scale"],
        height=512, width=512,
    )
    torch.cuda.synchronize()
    filtered = bool(result.nsfw_content_detected and result.nsfw_content_detected[0])
    return result.images[0], time.perf_counter() - started, filtered


def check_adapter(adapter, config):
    adapter = Path(adapter)
    parent_config = read_json(adapter.parent / "run_config.json")
    for key in ("model_id", "resolved_revision", "dataset_manifest_sha256", "dataset_info_sha256"):
        if parent_config[key] != config[key]:
            raise ValueError(f"Adaptateur incompatible avec cette expérience : {key}.")
    if not (adapter / "pytorch_lora_weights.safetensors").is_file():
        raise FileNotFoundError(f"Adaptateur absent : {adapter}")


def generate(study, data, prompts_file, output, adapters, phase="validation", seeds=None, scales=None, inference_steps=None, device_mode=None):
    study, output = Path(study), Path(output)
    config = read_json(study / "experiment.json")
    if inference_steps is not None:
        if inference_steps < 1:
            raise ValueError('Le nombre de pas de génération doit être positif.')
        config['inference_steps'] = inference_steps
    if device_mode is not None:
        if device_mode not in ('cuda', 'offload'):
            raise ValueError('Mode de placement inconnu.')
        config['device_mode'] = device_mode
    if seeds is not None:
        config["evaluation_seeds"] = list(dict.fromkeys(seeds))
    if scales is not None:
        config["evaluation_scales"] = list(dict.fromkeys(scales))
    if any(not 0 <= scale <= 1.5 for scale in config["evaluation_scales"]):
        raise ValueError("Intensités attendues entre 0 et 1.5.")
    verify_dataset(data)
    if sha256(Path(data) / "dataset_info.json") != config["dataset_info_sha256"]:
        raise ValueError("Le jeu de données ne correspond pas à l'entraînement.")
    if phase == "test":
        if len(adapters) != 1:
            raise ValueError("Le test final requiert exactement un adaptateur sélectionné sur la validation.")
        if len(config["evaluation_scales"]) != 1:
            raise ValueError("Fixer l'intensité retenue en validation avec --scales avant le test final.")
        prompts = [{"id": row["id"], "set": "test", "prompt": row["text"]} for row in read_jsonl(Path(data) / "test" / "metadata.jsonl")]
    else:
        prompts = read_json(prompts_file)
        if any(p["set"] not in ("validation", "generalization", "control") for p in prompts):
            raise ValueError("La liste de validation ne doit contenir aucun prompt de test.")
    for adapter in adapters:
        check_adapter(adapter, config)
    if output.exists():
        raise FileExistsError(f"Dossier de génération existant : {output}")
    pipeline = load_pipeline(config)
    output.mkdir(parents=True)
    write_json(output / "generation_config.json", {
        "experiment": config, "phase": phase, "prompts": prompts,
        "dataset_info_sha256": config["dataset_info_sha256"],
        "scheduler": "DPMSolverMultistepScheduler", "adapter_paths": [str(p) for p in adapters],
        "adapter_sha256": {str(p): sha256(Path(p) / "pytorch_lora_weights.safetensors") for p in adapters},
        "expected_images": len(prompts) * len(config["evaluation_seeds"]) * (1 + len(adapters) * len(config["evaluation_scales"])),
        "training_metrics": [{"variant": f"{Path(p).parent.name}_{Path(p).name}", **read_json(Path(p) / "metrics.json")} for p in adapters],
    })
    variants = [(None, "baseline", 0.0)]
    for adapter in adapters:
        label = f"{Path(adapter).parent.name}_{Path(adapter).name}"
        variants.extend((adapter, label, scale) for scale in config["evaluation_scales"])
    active = None
    completed_images, generation_seconds = 0, 0.0
    total_images = len(prompts) * len(config['evaluation_seeds']) * len(variants)
    # Append after every image: interrupted Colab sessions retain completed results.
    with (output / "images.jsonl").open("w", encoding="utf-8", buffering=1) as records:
        for adapter, label, scale in variants:
            if adapter is not None and adapter != active:
                if active is not None:
                    pipeline.unload_lora_weights()
                pipeline.load_lora_weights(str(adapter), adapter_name="zellige")
                active = adapter
            if adapter is not None:
                pipeline.set_adapters("zellige", adapter_weights=float(scale))
            for prompt in prompts:
                for seed in config["evaluation_seeds"]:
                    name = f"{label}_s{scale:g}_{prompt['id']}_{seed}.png"
                    image, elapsed, filtered = render(pipeline, prompt["prompt"], seed, config)
                    image.save(output / name)
                    row = {"file_name": name, "variant": label, "scale": scale, "prompt_id": prompt["id"], "prompt_set": prompt["set"], "prompt": prompt["prompt"], "seed": seed, "seconds": elapsed, "safety_filtered": filtered, "sha256": sha256(output / name)}
                    records.write(json.dumps(row, ensure_ascii=False) + "\n")
                    completed_images += 1
                    generation_seconds += elapsed
                    remaining = (total_images - completed_images) * generation_seconds / completed_images / 60
                    print(f'{completed_images}/{total_images} images | reste estimé {remaining:.1f} min de génération', flush=True)
            print(f"Généré : {label}, intensité={scale}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="runs/study")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--prompts", default="configs/prompts.json")
    parser.add_argument("--out", default="outputs/validation")
    parser.add_argument("--adapter", action="append", default=[])
    parser.add_argument("--all-checkpoints", action="store_true")
    parser.add_argument("--phase", choices=["validation", "test"], default="validation")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--scales", nargs="+", type=float)
    parser.add_argument('--inference-steps', type=int)
    parser.add_argument('--device-mode', choices=['cuda', 'offload'])
    args = parser.parse_args()
    if args.adapter and args.all_checkpoints:
        parser.error("Choisir --adapter OU --all-checkpoints.")
    adapters = [Path(p) for p in args.adapter]
    if args.all_checkpoints:
        adapters = sorted(Path(args.study).glob("rank-*/step-*/"))
        if not adapters:
            parser.error("Aucun checkpoint disponible.")
    generate(args.study, args.data, args.prompts, args.out, adapters, args.phase, args.seeds, args.scales, args.inference_steps, args.device_mode)


if __name__ == "__main__":
    main()

