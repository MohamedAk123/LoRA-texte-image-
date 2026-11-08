"""CLIP cosine, nearest training images and honest human-rating templates."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .common import read_json, read_jsonl, sha256, write_json
from .data import verify_dataset


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_deltas(rows):
    baseline = {(r["prompt_id"], r["seed"]): r for r in rows if r["variant"] == "baseline" and not r["safety_filtered"]}
    for row in rows:
        base = baseline.get((row["prompt_id"], row["seed"]))
        row["clip_cosine_delta_vs_base"] = None if base is None or row["safety_filtered"] else row["clip_text_cosine"] - base["clip_text_cosine"]
    return rows


def evaluate(generation, data, output):
    import torch
    from transformers import CLIPModel, CLIPProcessor
    generation, data, output = Path(generation), Path(data), Path(output)
    verify_dataset(data)
    generation_config = read_json(generation / "generation_config.json")
    if sha256(data / "dataset_info.json") != generation_config["dataset_info_sha256"]:
        raise ValueError("Les images de référence diffèrent du jeu utilisé.")
    if output.exists():
        raise FileExistsError(f"Dossier de mesures existant : {output}")
    rows = read_jsonl(generation / "images.jsonl")
    if not rows:
        raise ValueError("Aucune image générée.")
    conditions = {(r["variant"], r["scale"], r["prompt_id"], r["seed"]) for r in rows}
    if len(rows) != generation_config["expected_images"] or len(conditions) != len(rows):
        raise ValueError("Génération incomplète ou conditions dupliquées ; terminer/recommencer avant comparaison.")
    for row in rows:
        if sha256(generation / row["file_name"]) != row["sha256"]:
            raise ValueError(f"Image générée modifiée : {row['file_name']}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "openai/clip-vit-base-patch32"
    revision = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    # This official revision provides only pytorch_model.bin. Torch >=2.6 and
    # weights_only=True avoid arbitrary-object unpickling and remote conversion.
    model = CLIPModel.from_pretrained(model_id, revision=revision, use_safetensors=False, weights_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id, revision=revision)

    @torch.inference_mode()
    def image_features(paths):
        features = []
        for start in range(0, len(paths), 8):
            images = []
            for path in paths[start:start + 8]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            batch = processor(images=images, return_tensors="pt").to(device)
            values = model.get_image_features(**batch)
            features.append(torch.nn.functional.normalize(values, dim=-1).cpu())
        return torch.cat(features)

    train_rows = read_jsonl(data / "train" / "metadata.jsonl")
    train_features = image_features([data / "train" / row["file_name"] for row in train_rows])
    generated_features = image_features([generation / row["file_name"] for row in rows])
    test_rows, test_features = [], None
    if generation_config["phase"] == "test":
        test_rows = read_jsonl(data / "test" / "metadata.jsonl")
        test_features = image_features([data / "test" / row["file_name"] for row in test_rows])
    measured, human = [], []
    output.mkdir(parents=True)
    for index, row in enumerate(rows):
        with torch.inference_mode():
            inputs = processor(text=[row["prompt"]], return_tensors="pt", padding=True, truncation=True).to(device)
            text_feature = torch.nn.functional.normalize(model.get_text_features(**inputs), dim=-1).cpu()[0]
        similarities = generated_features[index] @ train_features.T
        nearest = int(similarities.argmax())
        filtered = row["safety_filtered"]
        metric = {
            **row, "clip_text_cosine": None if filtered else float(generated_features[index] @ text_feature),
            "nearest_train_id": None if filtered else train_rows[nearest]["id"],
            "nearest_train_cosine": None if filtered else float(similarities[nearest]),
            "nearest_test_cosine": None,
        }
        if test_features is not None and not filtered:
            metric["nearest_test_cosine"] = float((generated_features[index] @ test_features.T).max())
        measured.append(metric)
        human.append({"file_name": row["file_name"], "prompt": row["prompt"], "respect_texte_1_5": "", "qualite_motif_1_5": "", "diversite_1_5": "", "copie_suspecte_oui_non": "", "commentaire": ""})
        if not filtered:
            sheet = Image.new("RGB", (1024, 540), "white")
            for column, path in enumerate((generation / row["file_name"], data / "train" / train_rows[nearest]["file_name"])):
                with Image.open(path) as im:
                    sheet.paste(ImageOps.fit(im.convert("RGB"), (512, 512)), (column * 512, 0))
            draw = ImageDraw.Draw(sheet)
            draw.text((5, 515), "Image generee", fill="black")
            draw.text((517, 515), f"Train le plus proche : {train_rows[nearest]['id']}", fill="black")
            (output / "nearest_neighbors").mkdir(exist_ok=True)
            sheet.save(output / "nearest_neighbors" / row["file_name"])
    paired_deltas(measured)
    write_csv(output / "metrics.csv", measured)
    write_csv(output / "human_ratings.csv", human)
    grouped = defaultdict(list)
    for row in measured:
        grouped[(row["variant"], row["scale"], row["prompt_set"])].append(row)
    summary = []
    for (variant, scale, prompt_set), group in grouped.items():
        record = {"variant": variant, "scale": scale, "prompt_set": prompt_set, "n_images": len(group), "n_filtered": sum(r["safety_filtered"] for r in group)}
        for key in ("clip_text_cosine", "clip_cosine_delta_vs_base", "nearest_train_cosine", "nearest_test_cosine", "seconds"):
            values = [r[key] for r in group if r.get(key) is not None and not r["safety_filtered"]]
            record[key + "_mean"] = float(np.mean(values)) if values else None
            record[key + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summary.append(record)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "training_costs.csv", generation_config["training_metrics"])
    write_json(output / "evaluation_info.json", {"clip_model": model_id, "revision": revision, "phase": generation_config["phase"], "limitations": "CLIP est un indicateur de proximité sémantique ; il ne prouve ni la qualité géométrique ni la mémorisation. Inspection humaine requise. Aucun FID sur ce mini-jeu."})
    print(f"Mesures pour {len(rows)} images ; notes humaines à renseigner dans {output / 'human_ratings.csv'}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation", default="outputs/validation")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--out", default="outputs/evaluation")
    args = parser.parse_args()
    evaluate(args.generation, args.data, args.out)


if __name__ == "__main__":
    main()

