"""Package only source code, selected images and the validated dataset for Colab."""
import zipfile
from pathlib import Path

from zellige_lora.common import local_path, read_jsonl, sha256
from zellige_lora.data import verify_dataset


def main():
    root = Path.cwd().resolve()
    verify_dataset(root / "data/processed")
    included = {root / name for name in ("pyproject.toml", "README.md")}
    for folder in ("zellige_lora", "configs", "docs", "tests", "scripts", "output/jupyter-notebook", "data/processed"):
        included.update(path for path in (root / folder).rglob("*") if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc")
    for name in ("manifest.jsonl", "license_evidence.json", "curation_decisions.json", "ATTRIBUTION.md"):
        included.add(root / "data" / name)
    for row in read_jsonl(root / "data/manifest.jsonl"):
        included.add(local_path(root / "data", row["file_name"]))
    output = root / "dist/zellige-lora-colab.zip"
    output.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(included):
            archive.write(path, path.relative_to(root).as_posix())
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive corrompue.")
    output.with_suffix(".zip.sha256").write_text(f"{sha256(output)}  {output.name}\n", encoding="ascii")
    print(f"{output.name} : {len(included)} fichiers, {output.stat().st_size / 1024**2:.1f} Mio ; intégrité vérifiée.")


if __name__ == "__main__":
    main()
