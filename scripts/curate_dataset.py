"""Materialise the visual review performed on the downloaded candidates."""
from pathlib import Path

from zellige_lora.common import read_json, read_jsonl, write_json, write_jsonl
from zellige_lora.commons import contact_sheets
from zellige_lora.data import square_image

# Captions describe the selected square crop, never the photographer's name.
SELECTION = {
    "2185435": ("historic-palmettes", "A close-up photograph of Moroccan zellige with blue, white, green and ochre geometric tiles beneath black and white pointed shapes.", None),
    "19318978": ("marrakech-horizontal-bands", "A close-up photograph of Moroccan zellige with horizontal bands of red and white diamonds and multicolored geometric rosettes.", None),
    "20456730": ("dar-benkhadra", "A close-up photograph of Moroccan zellige with a blue and white star surrounded by green, black and ochre interlocking tiles.", [0.0, 0.18, 1.0, 0.97]),
    "22960536": ("rabat-radial", "A close-up photograph of Moroccan zellige with a large circular rosette, dark blue center, ochre ring and red geometric details.", None),
    "38262290": ("meknes-fountain", "A photograph of Moroccan zellige on an arched fountain panel with green, yellow and blue circular geometric rosettes.", [0.08, 0.1, 0.92, 0.91]),
    "49717188": ("moulay-idriss", "A close-up photograph of Moroccan zellige with a turquoise radial star, dark blue outlines and small yellow and white stars.", None),
    "54830020": ("chellah-column", "A close-up photograph of weathered Moroccan zellige on a column with white interlaced lines and turquoise, black and ochre tiles.", None),
    "56865634": ("chellah-fragment", "A close-up photograph of weathered Moroccan zellige with turquoise and blue star fragments and white interlaced lines on rough ochre plaster.", None),
    "61820650": ("fes-pink-rosettes", "A close-up photograph of Moroccan zellige with pink and green circular rosettes surrounded by dense white geometric patterns.", None),
    "62178640": ("blue-radial-rosette", "A close-up photograph of Moroccan zellige with a blue and white circular rosette surrounded by green, brown and white geometric tiles.", None),
    "63637570": ("ben-youssef-corner", "An oblique close-up photograph of Moroccan zellige at a wall corner with green, black, ochre and white geometric stars.", None),
    "68697540": ("fes-fountain-rosette", "A close-up photograph of Moroccan zellige with a large blue and ochre circular rosette and dense small blue and green geometric patterns.", None),
    "78236991": ("marrakech-star-band", "A close-up photograph of Moroccan zellige with green, black, ochre and white interlocking geometric stars.", [0.0, 0.74, 1.0, 1.0]),
    "104318570": ("saidia-circles", "A close-up photograph of Moroccan zellige with repeating green and blue circular medallions and white star shapes.", None),
    "129197630": ("dar-khalifa", "A close-up photograph of Moroccan zellige with green and ochre circular rosettes, small dark stars and a brass fountain spout.", None),
    "133795105": ("badi-panels", "A close-up photograph of a historic Moroccan zellige panel with blue and ochre elongated star petals on a white background.", [0.04, 0.04, 0.96, 0.94]),
    "133795108": ("badi-panels", "A close-up photograph of a historic Moroccan zellige panel with a large ochre radial star and small green and blue geometric tiles.", [0.05, 0.04, 0.96, 0.95]),
    "133795109": ("badi-panels", "A close-up photograph of a historic Moroccan zellige panel with repeating blue, green, black and ochre polygonal tiles on white.", [0.06, 0.08, 0.95, 0.94]),
    "133795118": ("badi-panels", "A close-up photograph of a historic Moroccan zellige panel with small black stars and blue and ochre radial flowers on white.", [0.05, 0.05, 0.96, 0.94]),
    "56865636": ("bahia-floor", "A close-up photograph of Moroccan zellige floor borders with blue and white lines, small stars and green and ochre circular rosettes.", None),
    "74574323": ("telouet-panels", "A photograph of Moroccan zellige on a wall with a recessed central panel, circular rosettes and blue, green and ochre geometric patterns.", [0.0, 0.32, 1.0, 0.99]),
}


def main():
    rows = read_jsonl("data/candidates.jsonl")
    extra = read_jsonl("data/telouet/candidates.jsonl")
    for row in extra:
        row["file_name"] = "telouet/" + row["file_name"]
    rows.extend(extra)
    selected, rejected = [], []
    evidence = {**read_json("data/commons_metadata.json"), **read_json("data/telouet/commons_metadata.json")}
    preview = Path("outputs/curation/selected")
    preview.mkdir(parents=True, exist_ok=True)
    for row in rows:
        key = row["id"].removeprefix("commons-")
        if key not in SELECTION:
            reason = "Vue trop large, sujet secondaire ou image trop proche d'une image retenue."
            if key in ("78238496", "31255875"):
                reason = "Même panneau/motif qu'une image retenue ; écartée pour réduire la redondance."
            rejected.append({"id": row["id"], "source_url": row["source_url"], "reason": reason})
            continue
        group, caption, crop = SELECTION[key]
        row.update({"group_id": group, "caption": caption, "crop_box": crop, "approved": True,
                    "visual_reviewed": True, "license_reviewed": True, "watermark_free": True,
                    "review_notes": "Examen visuel par l'assistant des planches et recadrages ; licence et auteur vérifiés dans les métadonnées Commons. Aucun filigrane visible. Relecture par l'équipe recommandée.",
                    "reviewed_on": "2026-11-07"})
        image = square_image(Path("data") / row["file_name"], crop)
        image.save(preview / f"{row['id']}.png")
        selected.append(row)
    if len(selected) != len(SELECTION):
        raise RuntimeError("Certains fichiers sélectionnés sont absents.")
    write_jsonl("data/manifest.jsonl", selected)
    write_json("data/curation_decisions.json", {"selected_count": len(selected), "rejected": rejected})
    write_json("data/license_evidence.json", {row["id"]: evidence[row["id"]] for row in selected})
    contact_sheets([{**row, "file_name": f"{row['id']}.png"} for row in selected], preview, preview)
    print(f"{len(selected)} images retenues ; examiner outputs/curation/selected avant préparation.")


if __name__ == "__main__":
    main()
