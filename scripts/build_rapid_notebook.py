"""Build a small GPU experiment notebook, reusing compatible trained adapters."""
import json
import textwrap
from pathlib import Path


def main():
    path = Path('output/jupyter-notebook/zellige_gpu_rapide.ipynb')
    notebook = json.loads(path.read_text(encoding='utf-8'))
    cells = []

    def add(kind, text):
        cell = {'cell_type': kind, 'id': f'rapid-{len(cells):02d}', 'metadata': {},
                'source': textwrap.dedent(text).strip().splitlines(keepends=True)}
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add('markdown', '''
    # Zellige marocain — LoRA sur GPU, parcours rapide

    Cahier des charges : un domaine précis, 20–50 images autorisées et légendées, 512 × 512,
    5–10 images de test, une première LoRA, comparaison de rangs et d'étapes, texte/coût/surapprentissage.
    Le projet fourni contient 21 images : 15 train, 6 test, avec licences et attributions.

    **Budget : rangs 4 et 8 × étapes 125 et 250 ; 40 images de validation + 24 de test final.**
    Le rang 4 sert de premier essai, puis le rang 8 complète la comparaison. Les checkpoints
    ne sont pas des répétitions indépendantes. Deux graines de génération, une graine d'entraînement.

    Optimisations : fp16, cache des distributions latentes et des textes pendant l'entraînement,
    batch 2 / accumulation 2, SDPA de PyTorch, modèle de génération maintenu sur GPU,
    DPM-Solver à 20 pas, réutilisation des adaptateurs complets, reprise image par image.
    Le cache conserve la distribution latente, pas un seul échantillon figé.

    Ton débit observé (≈1,24 s/mise à jour) donne **≈10 min de calcul pour 500 mises à jour**
    si tout est à entraîner, hors préparation. Avec tes adaptateurs existants compatibles : aucun
    entraînement supplémentaire. La durée des générations est estimée après les premières images.
    Aucune durée totale ni amélioration visuelle n'est garantie avant mesure.

    Activer **Exécution → Modifier le type d'exécution → GPU**. Utiliser la nouvelle archive
    `zellige-lora-gpu-rapide.zip`. Elle met à jour le code et conserve les dossiers runs/outputs existants.
    Ne pas exécuter simultanément l'ancien notebook. Les données sous /content restent temporaires :
    télécharger les sauvegardes proposées. Une simple reconnexion ne nécessite pas de réentraîner.
    ''')
    add('code', '''
    import os, sys, json, zipfile, subprocess, shutil, gc, time
    from pathlib import Path
    from datetime import datetime, timezone
    from google.colab import files
    PROJECT = Path('/content/zellige-lora')
    os.environ['USE_TF'] = '0'
    os.environ['USE_FLAX'] = '0'
    PROJECT.mkdir(parents=True, exist_ok=True)
    if not (PROJECT / '.rapid_v1_installed').exists():
        uploaded = files.upload()  # Choisir zellige-lora-gpu-rapide.zip
        archives = [name for name in uploaded if name.endswith('.zip')]
        if len(archives) != 1:
            raise ValueError('Importer exactement une archive du projet rapide.')
        with zipfile.ZipFile(archives[0]) as archive:
            for member in archive.infolist():
                dest = (PROJECT / member.filename).resolve()
                if not dest.is_relative_to(PROJECT.resolve()):
                    raise ValueError('Chemin non autorisé dans l’archive.')
                if Path(member.filename).parts[0] in ('runs', 'outputs'):
                    raise ValueError('L’archive source ne doit pas remplacer les résultats.')
            if not {'zellige_lora/resume_generation.py', 'scripts/build_rapid_notebook.py'}.issubset(archive.namelist()):
                raise ValueError('Cette archive ne contient pas le correctif de reprise.')
            archive.extractall(PROJECT)
        (PROJECT / '.rapid_v1_installed').write_text('1')
        del uploaded
    os.chdir(PROJECT)
    sys.path.insert(0, str(PROJECT))
    import importlib
    importlib.invalidate_caches()
    for module in list(sys.modules):
        if module == 'zellige_lora' or module.startswith('zellige_lora.'):
            del sys.modules[module]
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade-strategy',
                    'only-if-needed', '-e', '.[ml]'], check=True)
    import torch
    from IPython.display import display
    assert torch.cuda.is_available(), 'Activer un GPU Colab avant de continuer.'
    print(torch.cuda.get_device_name(), '| VRAM :', round(torch.cuda.get_device_properties(0).total_memory/1024**3, 1), 'Gio')
    if torch.cuda.get_device_properties(0).total_memory < 10 * 1024**3:
        raise RuntimeError('Ce parcours GPU direct est prévu pour une T4 15 Gio ou équivalent.')
    from zellige_lora.runner import run_module
    from zellige_lora.common import read_json, write_json, sha256
    def run(*args):
        run_module(PROJECT, *args)
    run('zellige_lora.data', 'verify')
    ''')
    add('markdown', '''
    ## Configuration et réutilisation
    Les 6 images de test restent réservées. Les adaptateurs complets compatibles sont recherchés
    avant tout entraînement. Un état stable est enregistré pour les reconnexions.
    Le tarif GPU reste vide si inconnu : les durées, mémoire et taille sont néanmoins mesurées.
    ''')
    add('code', '''
    config = read_json(PROJECT / 'configs/experiment_fast.json')
    config.update(ranks=[4, 8], checkpoints=[125, 250])
    CONFIG = PROJECT / 'configs/experiment_rapid.json'
    write_json(CONFIG, config)
    DATA = PROJECT / 'data/processed'
    info = read_json(DATA / 'dataset_info.json')
    STATE = PROJECT / 'rapid_state.json'
    keys = ['model_id', 'revision', 'resolution', 'seed', 'learning_rate', 'batch_size',
            'gradient_accumulation_steps', 'mixed_precision']

    def compatible(study):
        try:
            existing = read_json(study / 'experiment.json')
            return (all(existing[k] == config[k] for k in keys)
                    and existing['dataset_info_sha256'] == sha256(DATA / 'dataset_info.json'))
        except (OSError, KeyError, ValueError):
            return False

    def rank_complete(study, rank):
        try:
            run_config = read_json(study / f'rank-{rank}/run_config.json')
            if run_config['rank'] != rank or any(run_config[k] != config[k] for k in keys):
                return False
            if run_config['dataset_info_sha256'] != sha256(DATA / 'dataset_info.json'):
                return False
            for step in config['checkpoints']:
                folder = study / f'rank-{rank}/step-{step:04d}'
                metrics = read_json(folder / 'metrics.json')
                if metrics['step'] != step or metrics['rank'] != rank:
                    return False
                if (folder / 'pytorch_lora_weights.safetensors').stat().st_size != metrics['adapter_bytes']:
                    return False
            return True
        except (OSError, KeyError, ValueError):
            return False

    if STATE.exists():
        state = read_json(STATE)
        STUDY = Path(state['study'])
        if (STUDY / 'experiment.json').exists() and not compatible(STUDY):
            raise ValueError('Configuration différente de l’état enregistré ; conserver cet état et créer une nouvelle étude.')
    else:
        candidates = sorted((PROJECT / 'runs').glob('*/experiment.json'))
        matches = [p.parent for p in candidates if compatible(p.parent)
                   and all(rank_complete(p.parent, r) for r in config['ranks'])]
        STUDY = matches[-1] if matches else PROJECT / 'runs' / ('rapid_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
        write_json(STATE, {'study': str(STUDY)})
    OUT = PROJECT / 'outputs' / ('rapid_' + STUDY.name)
    OUT.mkdir(parents=True, exist_ok=True)
    print('Étude :', STUDY)
    print('Rangs déjà complets :', [r for r in config['ranks'] if rank_complete(STUDY, r)])
    ''')
    add('markdown', '''
    ## Premier essai puis comparaison
    Les rangs complets sont réutilisés. Chaque rang neuf produit deux checkpoints dans une seule
    trajectoire. Si un rang est interrompu, ses fichiers sont archivés et seul ce rang redémarre :
    la reprise de l'état de l'optimiseur n'est pas implémentée. Budget maximal : 250 mises à jour par rang.
    ''')
    add('code', '''
    for rank in config['ranks']:
        if rank_complete(STUDY, rank):
            print(f'Rang {rank} déjà complet : entraînement évité.')
            continue
        partial = (STUDY / f'rank-{rank}').resolve()
        if partial.exists():
            assert partial.is_relative_to(STUDY.resolve())
            archived = STUDY / ('interrupted_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
            archived.mkdir(parents=True)
            partial.rename(archived / partial.name)
            print('Rang incomplet archivé ; redémarrage de ce rang uniquement.')
        run('zellige_lora.train', '--config', CONFIG, '--out', STUDY, '--ranks', rank)
    import pandas as pd
    checkpoints = [STUDY / f'rank-{r}/step-{s:04d}' for r in config['ranks'] for s in config['checkpoints']]
    display(pd.DataFrame([read_json(p / 'metrics.json') for p in checkpoints])[
        ['rank', 'step', 'training_seconds_cumulative', 'peak_allocated_gib', 'adapter_bytes', 'loss']])
    # Sauvegarde des adaptateurs avant la génération.
    backup = shutil.make_archive('/content/zellige_adaptateurs_rapide', 'zip', PROJECT, 'runs')
    files.download(backup)
    ''')
    add('markdown', '''
    ## Comparaison GPU — 40 images
    Quatre prompts (deux motifs, une composition nouvelle, un contrôle hors domaine), deux graines,
    base + quatre adaptateurs à intensité 1.0. Même scheduler, 20 pas, taille, prompts et graines pour tous.
    Deux graines permettent une première inspection de diversité, mais restent insuffisantes pour une
    conclusion statistique robuste. Les anciennes générations à 30 pas sont conservées séparément.
    Le modèle reste sur GPU ; aucune attention slicing ni offload CPU dans ce parcours.
    Une image est sauvegardée à la fois pour permettre la reprise exacte.
    ''')
    add('code', '''
    all_prompts = read_json(PROJECT / 'configs/prompts.json')
    prompts = [p for p in all_prompts if p['id'] in ('v01', 'v02', 'g01', 'c01')]
    PROMPTS = OUT / 'prompts.json'
    if PROMPTS.exists() and read_json(PROMPTS) != prompts:
        raise ValueError('Prompts modifiés : utiliser une nouvelle sortie.')
    write_json(PROMPTS, prompts)
    VALIDATION = OUT / 'validation'

    def generate_or_resume(destination, adapters, phase='validation'):
        if (destination / 'generation_config.json').exists():
            saved = read_json(destination / 'generation_config.json')
            if (saved['adapter_paths'] != [str(a) for a in adapters] or saved['phase'] != phase
                    or saved['experiment']['inference_steps'] != 20
                    or saved['experiment']['evaluation_seeds'] != [123, 456]
                    or saved['experiment']['evaluation_scales'] != [1.0]
                    or (phase == 'validation' and saved['prompts'] != prompts)):
                raise ValueError('Plan de reprise différent ; conserver la sortie et choisir un nouveau dossier.')
            run('zellige_lora.resume_generation', '--generation', destination, '--data', DATA)
        else:
            args = ['zellige_lora.inference', '--study', STUDY, '--data', DATA,
                    '--out', destination, '--prompts', PROMPTS, '--phase', phase,
                    '--inference-steps', 20, '--device-mode', 'cuda',
                    '--seeds', 123, 456, '--scales', 1.0]
            for adapter in adapters:
                args.extend(['--adapter', adapter])
            run(*args)
    generate_or_resume(VALIDATION, checkpoints)
    ''')
    add('markdown', '''
    ## Évaluer texte, coût et surapprentissage
    CLIP fournit un indicateur de proximité texte-image, à compléter visuellement.
    Les planches de voisins du train aident à repérer une copie suspecte ; une forte similarité ne prouve
    pas une mémorisation. Comparer les graines, les deux durées et le prompt hors domaine.
    Les durées des checkpoints sont cumulatives : ne pas additionner 125 et 250 au sein d'un rang.
    ''')
    add('code', '''
    def measure(destination, output):
        if (output / 'summary.csv').exists() and (output / 'evaluation_info.json').exists():
            print('Mesures existantes :', output)
            return
        if output.exists():
            archived = output.with_name(output.name + '_interrupted_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
            output.rename(archived)
        run('zellige_lora.evaluate', '--generation', destination, '--data', DATA, '--out', output)
    EVAL = OUT / 'evaluation'
    measure(VALIDATION, EVAL)
    display(pd.read_csv(EVAL / 'summary.csv'))
    display(pd.read_csv(EVAL / 'training_costs.csv'))
    from PIL import Image
    from IPython.display import display
    records = [json.loads(line) for line in (VALIDATION / 'images.jsonl').read_text().splitlines() if line.strip()]
    # Planches avant/après : mêmes prompt et graine dans chaque ligne.
    for prompt in prompts:
        for seed in (123, 456):
            subset = [r for r in records if r['prompt_id'] == prompt['id'] and r['seed'] == seed]
            print(prompt['prompt'], '| graine', seed)
            print(' | '.join(r['variant'] for r in subset))
            canvas = Image.new('RGB', (256 * len(subset), 256), 'white')
            for i, row in enumerate(subset):
                with Image.open(VALIDATION / row['file_name']) as image:
                    canvas.paste(image.resize((256, 256)), (i * 256, 0))
            display(canvas)
    print('Notes humaines à remplir :', EVAL / 'human_ratings.csv')
    print('Planches des voisins du train :', EVAL / 'nearest_neighbors')
    ''')
    add('markdown', '''
    ## Choisir avant le test final
    Comparer respect du texte, géométrie, diversité, signes de copie et coût. Renseigner la sélection
    ci-dessous après examen des images. Ne pas choisir uniquement la perte d'entraînement ou CLIP.
    La cellule s'arrête tant qu'aucune sélection n'est renseignée. Intensité de sélection : 1.0,
    seule intensité comparée dans ce parcours rapide. Le curseur de la démo reste disponible ensuite.
    ''')
    add('code', '''
    SELECTED_CHECKPOINT = None  # 'rank-4/step-0125', 'rank-4/step-0250', 'rank-8/step-0125' ou 'rank-8/step-0250'
    REASON = ''                # Résumer les observations qui justifient le choix.
    selection_file = OUT / 'selection.json'
    if selection_file.exists():
        choice = read_json(selection_file)
    else:
        allowed = [str(p.relative_to(STUDY)) for p in checkpoints]
        if SELECTED_CHECKPOINT not in allowed or not REASON.strip():
            raise ValueError('Renseigner le checkpoint et sa justification après inspection visuelle.')
        choice = {'checkpoint': SELECTED_CHECKPOINT, 'reason': REASON, 'scale': 1.0}
        write_json(selection_file, choice)
    SELECTED = STUDY / choice['checkpoint']
    print('Sélection figée :', choice)
    ''')
    add('markdown', '''
    ## Test final — 24 images
    Six légendes réservées × deux graines × base/adaptateur choisi. Aucune de ces images de référence
    n'a servi à l'entraînement. Rapporter les résultats sans modifier le choix en fonction du test.
    ''')
    add('code', '''
    FINAL = OUT / 'final_test'
    generate_or_resume(FINAL, [SELECTED], phase='test')
    measure(FINAL, OUT / 'final_evaluation')
    display(pd.read_csv(OUT / 'final_evaluation/summary.csv'))
    ''')
    # Keep the already authored interactive demo and adapt it to the fast runtime.
    old = json.loads(Path('output/jupyter-notebook/zellige_lora_colab.ipynb').read_text(encoding='utf-8'))
    demo = next(''.join(c['source']) for c in old['cells'] if c['cell_type']=='code' and 'import ipywidgets as widgets' in ''.join(c['source']))
    demo = demo.replace("config = read_json(STUDY / 'experiment.json')", "config = read_json(STUDY / 'experiment.json')\nconfig.update(inference_steps=20, device_mode='cuda')\nSELECTED_SCALE = 1.0")
    add('markdown', '## Démo facultative\nPrompt, intensité et avant/après avec la même graine. Le chargement utilise le GPU et les générations supplémentaires ne font pas partie du budget de 64 images.')
    add('code', demo)
    add('markdown', '''
    ## Sauvegarde et rapport
    Exécuter cette cellule après toute étape importante, même sans avoir terminé le test final.
    Les archives téléchargées sont nécessaires pour restaurer les résultats si le runtime est supprimé.
    Compléter docs/RAPPORT_EXPERIMENTAL.md : tableaux, notes humaines, choix, cas d'échec et limites.
    Conclusion exploratoire : seulement deux rangs, deux durées et deux graines de génération.

    Sources : [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5),
    [LoRA](https://huggingface.co/docs/diffusers/en/training/lora),
    [placement mémoire/GPU](https://huggingface.co/docs/diffusers/v0.35.1/en/optimization/memory).
    ''')
    add('code', '''
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    archive_path = Path('/content') / f'zellige_rapide_resultats_{stamp}.zip'
    with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for root in (PROJECT / 'runs', OUT):
            if root.exists():
                for path in root.rglob('*'):
                    if path.is_file():
                        archive.write(path, path.relative_to(PROJECT))
        archive.write(STATE, STATE.relative_to(PROJECT))
    files.download(str(archive_path))
    ''')
    notebook['cells'] = cells
    notebook['metadata'].update({'accelerator': 'GPU', 'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}, 'colab': {'name': path.name}})
    notebook['nbformat_minor'] = 5
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f'{path}: {len(cells)} cellules')


if __name__ == '__main__':
    main()
