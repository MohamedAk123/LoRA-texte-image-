"""Validate curated data, reject duplicates and create a group-disjoint 512px split."""
import argparse
import hashlib
import random
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .common import local_path, read_json, read_jsonl, sha256, write_json, write_jsonl
from .commons import ALLOWED


def square_image(path, crop_box=None):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        if crop_box is not None:
            if len(crop_box) != 4 or not all(isinstance(v, (int, float)) for v in crop_box):
                raise ValueError("crop_box doit contenir quatre coordonnées normalisées.")
            left, top, right, bottom = crop_box
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError("Rectangle de recadrage invalide.")
            image = image.crop((round(left * image.width), round(top * image.height), round(right * image.width), round(bottom * image.height)))
        if min(image.size) < 512:
            raise ValueError(f"Image/recadrage trop petit (<512 px) : {path}")
        return ImageOps.fit(image, (512, 512), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def dhash(image):
    values = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = (values[:, 1:] > values[:, :-1]).flatten()
    return sum(int(bit) << index for index, bit in enumerate(bits))


def split_groups(rows, test_count, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row["id"])
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    solutions = {0: []}
    for key in keys:
        for size, chosen in list(solutions.items()):
            new_size = size + len(groups[key])
            if new_size <= test_count and new_size not in solutions:
                solutions[new_size] = chosen + [key]
    if test_count not in solutions:
        raise ValueError("Impossible de réserver ce nombre d'images sans couper un groupe de motifs.")
    test_groups = set(solutions[test_count])
    return {row["id"]: "test" if row["group_id"] in test_groups else "train" for row in rows}


def validate_rows(rows, root):
    selected = [row for row in rows if row.get("approved") is True]
    if not 20 <= len(selected) <= 50:
        raise ValueError(f"Il faut 20 à 50 images approuvées ; reçu : {len(selected)}.")
    ids, paths = set(), set()
    for row in selected:
        for field in ("id", "file_name", "caption", "group_id", "source_url", "author", "license", "license_url", "sha256"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Champ manquant : {field} ({row.get('id')})")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", row["id"]):
            raise ValueError("Identifiant d'image invalide.")
        if row["id"] in ids or row["file_name"] in paths:
            raise ValueError("Identifiant ou fichier présent plusieurs fois.")
        ids.add(row["id"])
        paths.add(row["file_name"])
        if not ALLOWED.fullmatch(row["license"]):
            raise ValueError(f"Licence non prise en charge : {row['license']}")
        if not all(row.get(field) is True for field in ("visual_reviewed", "license_reviewed", "watermark_free")):
            raise ValueError(f"Vérifications manquantes : {row['id']}")
        if not 5 <= len(row["caption"].split()) <= 60:
            raise ValueError(f"Légende trop courte ou trop longue : {row['id']}")
        path = local_path(root, row["file_name"])
        if not path.is_file() or sha256(path) != row["sha256"]:
            raise ValueError(f"Fichier manquant ou modifié depuis la validation : {row['id']}")
    return selected


def prepare(manifest, root, output, test_count=6, seed=42, duplicate_distance=4):
    if not 5 <= test_count <= 10:
        raise ValueError("Le cahier des charges impose 5 à 10 images de test.")
    if not 0 <= duplicate_distance <= 64:
        raise ValueError("Distance de doublon invalide.")
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(f"Le jeu préparé existe déjà : {output}. Utiliser un nouveau dossier pour une nouvelle version.")
    rows = validate_rows(read_jsonl(manifest), root)
    images, hashes, pixels = {}, {}, set()
    for row in rows:
        image = square_image(local_path(root, row["file_name"]), row.get("crop_box"))
        digest, fingerprint = hashlib.sha256(image.tobytes()).hexdigest(), dhash(image)
        if digest in pixels:
            raise ValueError(f"Doublon exact après préparation : {row['id']}")
        for other_id, other_hash in hashes.items():
            distance = (fingerprint ^ other_hash).bit_count()
            if distance <= duplicate_distance:
                raise ValueError(f"Images trop semblables : {other_id} / {row['id']} (dHash={distance}). Examiner et exclure une image.")
        pixels.add(digest)
        hashes[row["id"]] = fingerprint
        images[row["id"]] = image
    splits = split_groups(rows, test_count, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="prepare-", dir=output.parent) as temp:
        build = Path(temp) / "dataset"
        metadata = {"train": [], "test": []}
        attribution = ["# Attribution des images", "", "Recadrage centré (ou crop_box), conversion RGB et redimensionnement à 512 × 512.", "Les images transformées conservent leur licence individuelle, notamment CC BY-SA.", ""]
        for row in rows:
            split = splits[row["id"]]
            name = f"{row['id']}.png"
            destination = build / split / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            images[row["id"]].save(destination)
            metadata[split].append({"file_name": name, "text": row["caption"], "id": row["id"], "group_id": row["group_id"], "sha256": sha256(destination)})
            attribution.append(f"- **{row['id']}** — {row['author']}. [{row['title']}]({row['source_url']}). [{row['license']}]({row['license_url']}). Modifications : recadrage et redimensionnement.")
        for split, items in metadata.items():
            write_jsonl(build / split / "metadata.jsonl", items)
        write_json(build / "dataset_info.json", {
            "domain": "zellige marocain", "resolution": 512, "seed": seed,
            "train_count": len(metadata["train"]), "test_count": len(metadata["test"]),
            "manifest_sha256": sha256(manifest), "duplicate_distance": duplicate_distance,
            "train_metadata_sha256": sha256(build / "train" / "metadata.jsonl"),
            "test_metadata_sha256": sha256(build / "test" / "metadata.jsonl"),
            "splits": splits, "group_disjoint": True
        })
        (build / "ATTRIBUTION.md").write_text("\n".join(attribution) + "\n", encoding="utf-8")
        build.rename(output)
    return verify_dataset(output)


def verify_dataset(root):
    root = Path(root)
    info = read_json(root / "dataset_info.json")
    groups, all_ids, total = {}, set(), 0
    fingerprints = []
    for split in ("train", "test"):
        path = root / split / "metadata.jsonl"
        if sha256(path) != info[f"{split}_metadata_sha256"]:
            raise ValueError(f"Métadonnées {split} modifiées.")
        rows = read_jsonl(path)
        if len(rows) != info[f"{split}_count"]:
            raise ValueError("Nombre d'images incohérent.")
        groups[split] = {row["group_id"] for row in rows}
        for row in rows:
            if row["id"] in all_ids:
                raise ValueError("Fuite de données : identifiant partagé.")
            all_ids.add(row["id"])
            image_path = local_path(root / split, row["file_name"])
            if sha256(image_path) != row["sha256"]:
                raise ValueError(f"Image modifiée : {row['id']}")
            with Image.open(image_path) as image:
                if image.size != (512, 512) or image.mode != "RGB":
                    raise ValueError("Format requis : RGB 512 × 512.")
                fingerprint = dhash(image)
            for previous in fingerprints:
                if (fingerprint ^ previous).bit_count() <= info["duplicate_distance"]:
                    raise ValueError("Doublon visuel dans le jeu préparé.")
            fingerprints.append(fingerprint)
        total += len(rows)
    if groups["train"] & groups["test"]:
        raise ValueError("Fuite de données : un motif est présent en entraînement et test.")
    if not 20 <= total <= 50 or not 5 <= info["test_count"] <= 10:
        raise ValueError("Effectifs non conformes au cahier des charges.")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify"])
    parser.add_argument("--manifest", default="data/manifest.jsonl")
    parser.add_argument("--root", default="data")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--test-count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    info = verify_dataset(args.output) if args.action == "verify" else prepare(args.manifest, args.root, args.output, args.test_count, args.seed)
    print(f"Jeu validé : {info['train_count']} entraînement + {info['test_count']} test ; RGB 512 × 512.")


if __name__ == "__main__":
    main()
