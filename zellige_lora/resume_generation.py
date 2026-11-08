"""Resume a saved generation plan without changing valid recorded images."""
import argparse
import json
import shutil
from pathlib import Path
from uuid import uuid4

from zellige_lora.common import local_path, read_json, read_jsonl, sha256
from zellige_lora.data import verify_dataset
from zellige_lora.inference import check_adapter, load_pipeline, render


def generation_jobs(saved):
    config = saved['experiment']
    variants = [(None, 'baseline', 0.0)]
    for adapter in saved['adapter_paths']:
        path = Path(adapter)
        label = f'{path.parent.name}_{path.name}'
        variants.extend((adapter, label, scale) for scale in config['evaluation_scales'])
    jobs = {}
    for adapter, label, scale in variants:
        for prompt in saved['prompts']:
            for seed in config['evaluation_seeds']:
                name = f"{label}_s{scale:g}_{prompt['id']}_{seed}.png"
                if name in jobs:
                    raise ValueError('Conditions dupliquées dans le plan enregistré.')
                jobs[name] = (adapter, {'file_name': name, 'variant': label, 'scale': scale,
                    'prompt_id': prompt['id'], 'prompt_set': prompt['set'],
                    'prompt': prompt['prompt'], 'seed': seed})
    if len(jobs) != saved['expected_images']:
        raise ValueError('Plan enregistré incohérent avec le nombre attendu.')
    return jobs


def verified_records(output, jobs):
    journal = output / 'images.jsonl'
    rows = read_jsonl(journal) if journal.exists() else []
    completed = set()
    for row in rows:
        name = row['file_name']
        if name not in jobs or name in completed:
            raise ValueError(f'Entrée inattendue ou dupliquée : {name}')
        expected = jobs[name][1]
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Conditions différentes du plan enregistré : {name}')
        path = local_path(output, name)
        if not path.is_file() or sha256(path) != row.get('sha256'):
            raise ValueError(f'Image enregistrée absente ou altérée : {name}. Aucun écrasement effectué.')
        completed.add(name)
    return completed


def resume(output, data):
    output, data = Path(output).resolve(), Path(data).resolve()
    saved = read_json(output / 'generation_config.json')
    verify_dataset(data)
    if sha256(data / 'dataset_info.json') != saved['dataset_info_sha256']:
        raise ValueError('Les données ne correspondent pas à la génération initiale.')
    jobs = generation_jobs(saved)
    for name in jobs:
        local_path(output, name)
    for adapter in saved['adapter_paths']:
        check_adapter(adapter, saved['experiment'])
        if sha256(Path(adapter) / 'pytorch_lora_weights.safetensors') != saved['adapter_sha256'][adapter]:
            raise ValueError(f'Adaptateur modifié : {adapter}')
    lock_path = output / '.resume.lock'
    with lock_path.open('x', encoding='utf-8') as lock:
        lock.write('Reprise en cours. Ne pas lancer une deuxième génération dans ce dossier.\n')
    try:
        completed = verified_records(output, jobs)
        print(f'{len(completed)}/{len(jobs)} images vérifiées ; {len(jobs)-len(completed)} à générer.', flush=True)
        if len(completed) == len(jobs):
            return
        pipeline = load_pipeline(saved['experiment'])
        active = None
        generated_now, seconds_now = 0, 0.0
        journal = output / 'images.jsonl'
        # A valid last JSON object may lack its final newline after interruption.
        if journal.exists() and journal.stat().st_size:
            with journal.open('rb') as check:
                check.seek(-1, 2)
                needs_newline = check.read(1) != b'\n'
            if needs_newline:
                with journal.open('ab') as handle:
                    handle.write(b'\n')
        with journal.open('a', encoding='utf-8', buffering=1) as handle:
            for name, (adapter, row) in jobs.items():
                if name in completed:
                    continue
                if adapter != active:
                    if active is not None:
                        pipeline.unload_lora_weights()
                    if adapter is not None:
                        pipeline.load_lora_weights(str(adapter), adapter_name='zellige')
                    active = adapter
                if adapter is not None:
                    pipeline.set_adapters('zellige', adapter_weights=float(row['scale']))
                image, seconds, filtered = render(pipeline, row['prompt'], row['seed'], saved['experiment'])
                destination = local_path(output, name)
                if destination.exists():
                    # Preserve an image saved before its journal entry was written.
                    shutil.copy2(destination, destination.with_name(f'{destination.stem}.untracked-{uuid4().hex}.png'))
                temporary = destination.with_suffix('.pending.png')
                image.save(temporary)
                temporary.replace(destination)
                record = {**row, 'seconds': seconds, 'safety_filtered': filtered, 'sha256': sha256(destination)}
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
                completed.add(name)
                generated_now += 1
                seconds_now += seconds
                remaining = (len(jobs) - len(completed)) * seconds_now / generated_now / 60
                print(f'{len(completed)}/{len(jobs)} — {row["variant"]}, intensité={row["scale"]} | reste estimé {remaining:.1f} min', flush=True)
        print('Génération complète. Évaluation possible.', flush=True)
    finally:
        lock_path.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generation', default='outputs/validation')
    parser.add_argument('--data', default='data/processed')
    arguments = parser.parse_args()
    resume(arguments.generation, arguments.data)
