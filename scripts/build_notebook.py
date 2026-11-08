"""Fill the notebook scaffold with the project's reproducible Colab workflow."""
import json
import textwrap
from pathlib import Path


def main():
    path = Path("output/jupyter-notebook/zellige_lora_colab.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = []

    def add(kind, source):
        cell = {"cell_type": kind, "id": f"zellige-{len(cells):02d}", "metadata": {}, "source": textwrap.dedent(source).strip().splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add("markdown", """
    # Zellige marocain : adapter Stable Diffusion avec LoRA

    **Projet 5 — notebook expérimental pour Google Colab.**

    Objectif : comparer les rangs 4/8/16 et les étapes 125/250 dans une campagne courte,
    avec une référence sans LoRA. La configuration longue 250/500/1 000 reste disponible.
    Le jeu contient 21 images avec licence et légende : 15 train, 6 test. Aucun résultat GPU n'est prérempli.

    Avant de commencer : choisir **Exécution → Modifier le type d'exécution → GPU**. Prévoir l'espace pour
    le modèle de base (plusieurs Go). Les quotas et le GPU disponible dépendent du compte Colab.
    Importer l'archive `zellige-lora-colab.zip` livrée avec le projet. Exécuter les cellules dans l'ordre.
    La première partie réalise un pilote ; examiner ses quatre images avant la campagne complète.
    """)
    add("code", """
    import os
    import sys
    import json
    import subprocess
    import zipfile
    from pathlib import Path
    from google.colab import files

    PROJECT = Path('/content/zellige-lora')
    if not (PROJECT / 'pyproject.toml').exists():
        uploaded = files.upload()
        archives = [name for name in uploaded if name.endswith('.zip')]
        if len(archives) != 1:
            raise ValueError('Importer exactement une archive ZIP du projet.')
        PROJECT.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archives[0]) as archive:
            for member in archive.infolist():
                target = (PROJECT / member.filename).resolve()
                if not target.is_relative_to(PROJECT.resolve()):
                    raise ValueError('Archive contenant un chemin non autorisé.')
            archive.extractall(PROJECT)
        del uploaded
    os.chdir(PROJECT)
    print('Projet :', PROJECT)
    """)
    add("markdown", """
    ## Environnement

    Les versions Diffusers/Transformers/PEFT/Accelerate sont fixées par le projet. PyTorch fourni par Colab
    est conservé si compatible. La révision du modèle est figée. Les versions réellement utilisées seront
    archivées à chaque étude. Si Colab demande un redémarrage après installation, le faire puis reprendre ici.
    """)
    add("code", """
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade-strategy', 'only-if-needed', '-e', '.[ml]'], check=True)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Activer un GPU dans les paramètres du runtime Colab.')
    print('PyTorch :', torch.__version__)
    print('GPU :', torch.cuda.get_device_name(0))
    print('VRAM (Gio) :', round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1))

    from zellige_lora.runner import run_module

    def run(*args):
        run_module(PROJECT, *args)
    """)
    add("markdown", """
    ## Vérifier les données et le code

    Les images du test ne sont pas affichées ici et ne sont pas chargées par l'entraînement.
    Les contrôles d'intégrité examinent leurs empreintes. Le manifest contient les légendes, auteurs,
    licences et choix de recadrage. Les fixtures synthétiques des tests logiciels ne font pas partie du jeu de données.
    """)
    add("code", """
    run('zellige_lora.data', 'verify')
    run('zellige_lora.train', '--plan-only')
    run('unittest', 'discover', '-s', 'tests', '-v')
    from zellige_lora.common import read_json, read_jsonl
    from PIL import Image
    from IPython.display import display
    train_rows = read_jsonl(PROJECT / 'data/processed/train/metadata.jsonl')
    for row in train_rows[:3]:
        print(row['text'])
        with Image.open(PROJECT / 'data/processed/train' / row['file_name']) as image:
            display(image.resize((256, 256)))
    """)
    add("markdown", """
    ## Pilote : rang 4, 250 étapes

    Le premier lancement télécharge le modèle de base. Seuls les poids LoRA du UNet sont optimisés.
    Le VAE et l'encodeur de texte restent gelés. Une étape comprend quatre micro-batchs d'une image.
    Ne pas relancer dans un dossier existant : choisir un nouveau nom si nécessaire.
    Aucun prix n'est supposé. Si vous disposez d'un tarif réel, renseigner `gpu_hourly_price` et `currency`
    dans la configuration avant de lancer l'étude.
    """)
    add("code", """
    PILOT = PROJECT / 'runs/pilot'
    run('zellige_lora.train', '--out', PILOT, '--ranks', '4', '--checkpoints', '250')
    print(json.dumps(read_json(PILOT / 'rank-4/step-0250/metrics.json'), indent=2, ensure_ascii=False))
    """)
    add("code", """
    run('zellige_lora.inference', '--study', PILOT, '--adapter', PILOT / 'rank-4/step-0250',
        '--prompts', 'configs/smoke_prompts.json', '--seeds', '123', '--scales', '1.0', '--out', 'outputs/pilot')
    for row in read_jsonl(PROJECT / 'outputs/pilot/images.jsonl'):
        print(row['variant'], row['prompt'], 'Filtrée :', row['safety_filtered'])
        with Image.open(PROJECT / 'outputs/pilot' / row['file_name']) as image:
            display(image.resize((384, 384)))
    """)
    add("markdown", """
    ## Campagne comparative courte

    Continuer après inspection du pilote. Les checkpoints 125/250 sont observés sur la même
    trajectoire pour chaque rang. Ce sont six configurations, pas six répétitions indépendantes.
    Une seule graine d'entraînement : les conclusions resteront exploratoires.

    Cette campagne réduit le total de 3 000 à 750 mises à jour. Batch 2 et accumulation 2 conservent
    quatre images par mise à jour. Le gain exact de débit reste à mesurer sur le GPU ; le pilote T4
    communiqué a pris 396,5 s pour 250 étapes, soit environ 20 min de calcul pour 750 étapes à débit
    identique, hors préparation. La plage 125–250 ne remplace pas l'étude des entraînements plus longs.

    Un processus séparé est lancé pour chaque rang, ce qui libère sa mémoire à la fin.
    Les journaux, phases de chargement et estimations de durée s'affichent dans le notebook.

    Les fichiers sous `/content` disparaissent à la suppression du runtime. Télécharger régulièrement les
    résultats avec la cellule de sauvegarde en fin de notebook. Pour une exécution longue, il est aussi possible
    de choisir un dossier Google Drive déjà monté comme `STUDY`. Le code ne reprend pas l'état de l'optimiseur.
    """)
    add("code", """
    from datetime import datetime, timezone
    CONFIG_STUDY = PROJECT / 'configs/experiment_fast.json'
    # Pour la grille longue, choisir configs/experiment.json avant le lancement.
    study_config = read_json(CONFIG_STUDY)
    study_stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    STUDY = PROJECT / 'runs' / f'study_{study_stamp}'
    for rank in study_config['ranks']:
        print(f'Démarrage du rang {rank}', flush=True)
        run('zellige_lora.train', '--config', CONFIG_STUDY, '--out', STUDY, '--ranks', rank)
    """)
    add("markdown", """
    ## Validation comparative et coût

    Avec la campagne courte : huit prompts × trois graines × (six adaptateurs × deux intensités + base)
    = **312 images**. La configuration longue produit 456 images.
    La génération et les métriques ajoutent du calcul après l'entraînement. Les mêmes prompts et graines
    servent à toutes les configurations. Les images du test restent réservées.
    """)
    add("code", """
    run('zellige_lora.inference', '--study', STUDY, '--all-checkpoints', '--out', 'outputs/validation')
    run('zellige_lora.evaluate', '--generation', 'outputs/validation', '--out', 'outputs/evaluation')
    import pandas as pd
    display(pd.read_csv(PROJECT / 'outputs/evaluation/summary.csv'))
    display(pd.read_csv(PROJECT / 'outputs/evaluation/training_costs.csv'))
    """)
    add("markdown", """
    ## Inspection humaine et sélection

    Examiner les générations et les planches `outputs/evaluation/nearest_neighbors/`, puis compléter
    `human_ratings.csv` : respect du texte, qualité géométrique, diversité entre graines et copie suspecte.
    CLIP seul ne suffit pas. Les temps des checkpoints sont cumulatifs : ne pas les additionner par rang.

    **Compléter les trois valeurs ci-dessous à partir de la validation.** L'absence de valeur arrête
    volontairement le notebook pour éviter de choisir un modèle arbitraire. Une fois sélectionnés, ne pas
    modifier le checkpoint ou l'intensité en fonction des résultats du test.
    """)
    add("code", """
    SELECTED_CHECKPOINT = None  # Exemple de format : 'rank-8/step-0250', à justifier sur validation.
    SELECTED_SCALE = None       # Une intensité réellement évaluée : 0.5 ou 1.0.
    SELECTION_REASON = ''       # Qualité, fidélité, coût et signaux de surapprentissage observés.
    if not SELECTED_CHECKPOINT or SELECTED_SCALE not in (0.5, 1.0) or not SELECTION_REASON.strip():
        raise ValueError('Renseigner la sélection et sa justification après l’inspection de validation.')
    SELECTED = STUDY / SELECTED_CHECKPOINT
    from zellige_lora.inference import check_adapter
    from zellige_lora.common import write_json
    check_adapter(SELECTED, read_json(STUDY / 'experiment.json'))
    selection_path = STUDY / 'selection.json'
    if selection_path.exists():
        raise FileExistsError('Une sélection est déjà enregistrée ; la conserver pour ce test final.')
    write_json(selection_path, {'checkpoint': SELECTED_CHECKPOINT, 'scale': SELECTED_SCALE, 'reason': SELECTION_REASON})
    """)
    add("markdown", """
    ## Test final de généralisation

    Six légendes réservées × trois graines × deux modèles = **36 images**.
    Comparer le résultat à la base et rapporter les échecs. Une ressemblance avec un motif connu n'est
    pas automatiquement une mémorisation ; inspecter ensemble les voisins et la diversité.
    """)
    add("code", """
    run('zellige_lora.inference', '--study', STUDY, '--adapter', SELECTED, '--phase', 'test',
        '--scales', str(SELECTED_SCALE), '--out', 'outputs/final_test')
    run('zellige_lora.evaluate', '--generation', 'outputs/final_test', '--out', 'outputs/final_evaluation')
    display(pd.read_csv(PROJECT / 'outputs/final_evaluation/summary.csv'))
    """)
    add("markdown", """
    ## Démonstration interactive dans Colab

    Écrire un prompt et régler l'intensité. Les deux images utilisent la même graine.
    L'intensité zéro permet de vérifier le retour à la base. L'interface ci-dessous fonctionne dans le
    notebook sans publier de lien public. Une application Gradio locale est également fournie dans le dépôt.
    """)
    add("code", """
    import ipywidgets as widgets
    from zellige_lora.inference import load_pipeline, render
    config = read_json(STUDY / 'experiment.json')
    pipe = load_pipeline(config)
    pipe.load_lora_weights(str(SELECTED), adapter_name='zellige')
    prompt_widget = widgets.Textarea(value='A close-up photograph of Moroccan zellige, blue and white geometric ceramic mosaic, front view.', description='Prompt :', layout=widgets.Layout(width='95%'))
    strength_widget = widgets.FloatSlider(value=SELECTED_SCALE, min=0, max=1.5, step=0.05, description='Intensité :')
    seed_widget = widgets.BoundedIntText(value=123, min=0, max=2**32-1, description='Graine :')
    compare_button = widgets.Button(description='Comparer avant/après', button_style='primary')
    result_widget = widgets.Output()

    def compare(_):
        compare_button.disabled = True
        try:
            with result_widget:
                result_widget.clear_output(wait=True)
                if not prompt_widget.value.strip():
                    print('Saisir un prompt.')
                    return
                pipe.disable_lora()
                try:
                    before, _, flag_before = render(pipe, prompt_widget.value, seed_widget.value, config)
                finally:
                    pipe.enable_lora()
                pipe.set_adapters('zellige', adapter_weights=strength_widget.value)
                after, _, flag_after = render(pipe, prompt_widget.value, seed_widget.value, config)
                canvas = Image.new('RGB', (1024, 512))
                canvas.paste(before, (0, 0))
                canvas.paste(after, (512, 0))
                print('Gauche : base | Droite : LoRA. Images filtrées :', flag_before, flag_after)
                display(canvas)
        finally:
            compare_button.disabled = False

    compare_button.on_click(compare)
    display(widgets.VBox([prompt_widget, strength_widget, seed_widget, compare_button, result_widget]))
    """)
    add("markdown", """
    ## Sauvegarder et rédiger le bilan

    Cette cellule peut être exécutée après le pilote et après chaque étape importante. Elle exporte les
    adaptateurs et résultats présents. Compléter `docs/RAPPORT_EXPERIMENTAL.md` avec les mesures réelles,
    les notes humaines, la configuration retenue et les limites. Ne pas annoncer d'amélioration sans comparaison.
    """)
    add("code", """
    from datetime import datetime, timezone
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
    archive_path = Path('/content') / f'zellige-resultats-{stamp}.zip'
    with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as archive:
        roots = [('runs', PROJECT / 'runs'), ('outputs', PROJECT / 'outputs')]
        if 'STUDY' in globals() and not STUDY.resolve().is_relative_to((PROJECT / 'runs').resolve()):
            roots.append(('external_study', STUDY))
        for prefix, root in roots:
            if root.exists():
                for path in sorted(root.rglob('*')):
                    if path.is_file():
                        archive.write(path, str(Path(prefix) / path.relative_to(root)))
    files.download(str(archive_path))
    """)
    notebook["cells"] = cells
    notebook["metadata"].update({"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.12"}, "accelerator": "GPU", "colab": {"name": "zellige_lora_colab.ipynb"}})
    notebook["nbformat_minor"] = 5
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Notebook : {len(cells)} cellules, sorties vides.")


if __name__ == "__main__":
    main()

