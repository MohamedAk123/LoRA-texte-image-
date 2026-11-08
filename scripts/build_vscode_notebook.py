"""Adapt the rapid notebook's file transfer cells to the Colab VS Code extension."""
import ast
import json
import textwrap
from pathlib import Path


def main():
    source = Path('output/jupyter-notebook/zellige_gpu_rapide.ipynb')
    destination = source.with_name('zellige_gpu_rapide_vscode.ipynb')
    notebook = json.loads(source.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        text = ''.join(cell['source'])
        if cell['cell_type'] == 'code':
            text = text.replace('from google.colab import files\n', '')
            old = '''    uploaded = files.upload()  # Choisir zellige-lora-gpu-rapide.zip
    archives = [name for name in uploaded if name.endswith('.zip')]
    if len(archives) != 1:
        raise ValueError('Importer exactement une archive du projet rapide.')
    with zipfile.ZipFile(archives[0]) as archive:'''
            new = '''    archive_path = Path('/content/zellige-lora-gpu-rapide.zip')
    if not archive_path.is_file():
        raise FileNotFoundError('Dans VS Code : clic droit sur zellige-lora-gpu-rapide.zip > Upload to Colab. Le fichier doit être dans /content.')
    with zipfile.ZipFile(archive_path) as archive:'''
            text = text.replace(old, new).replace('    del uploaded\n', '')
            text = text.replace('files.download(backup)', "print('Sauvegarde prête :', backup, '\\nDans le panneau Colab > Contents, télécharger ce ZIP avec Download.')")
            text = text.replace('files.download(str(archive_path))', "print('Résultats prêts :', archive_path, '\\nDans le panneau Colab > Contents, télécharger ce ZIP avec Download.')")
            if 'files.upload' in text or 'files.download' in text:
                raise ValueError('Il reste un transfert réservé au navigateur.')
            ast.parse(text)
        else:
            text = text.replace('Activer **Exécution → Modifier le type d’exécution → GPU**.',
                                'Dans VS Code, sélectionner le noyau **Colab → serveur GPU → Python 3**.')
            text = text.replace('Activer **Exécution → Modifier le type d\'exécution → GPU**.',
                                'Dans VS Code, sélectionner le noyau **Colab → serveur GPU → Python 3**.')
        cell['source'] = text.splitlines(keepends=True)
    introduction = textwrap.dedent('''
    # Utilisation dans VS Code

    1. Sélectionner le noyau Python du serveur Colab GPU. CUDA doit être disponible.
    2. Dans l'explorateur LOCAL de VS Code, clic droit sur `zellige-lora-gpu-rapide.zip`
       puis **Upload to Colab**. Vérifier sa présence dans le panneau **Colab → Contents → /content**.
    3. Exécuter les cellules dans l'ordre. L'import utilise le fichier déjà téléversé.
    4. Pour retrouver les anciens adaptateurs sur ce nouveau serveur, téléverser aussi
       `zellige_adaptateurs.zip` si cette sauvegarde a été téléchargée auparavant.
       La cellule de restauration ci-dessous est facultative et préserve les fichiers existants.
    5. Les sauvegardes produites restent sur le serveur jusqu'au téléchargement via le panneau
       **Colab → Contents → clic droit sur le ZIP → Download**. Elles ne sont pas automatiquement
       copiées sur l'ordinateur. Télécharger avant la fin du runtime.

    Guide de l'extension : https://github.com/googlecolab/colab-vscode/wiki/User-Guide
    ''').strip()
    notebook['cells'].insert(0, {'cell_type': 'markdown', 'id': 'vscode-transfer-guide',
                               'metadata': {}, 'source': introduction.splitlines(keepends=True)})
    restore = textwrap.dedent('''
    # Facultatif : restaurer la sauvegarde des adaptateurs avant leur recherche.
    BACKUP_ARCHIVE = Path('/content/zellige_adaptateurs.zip')
    if BACKUP_ARCHIVE.is_file():
        with zipfile.ZipFile(BACKUP_ARCHIVE) as archive:
            members = [member for member in archive.infolist() if not member.is_dir()]
            for member in members:
                relative = Path(member.filename)
                target = (PROJECT / relative).resolve()
                if not relative.parts or relative.parts[0] != 'runs' or not target.is_relative_to(PROJECT.resolve()):
                    raise ValueError('La sauvegarde doit contenir uniquement le dossier runs/.')
                if target.exists() and target.read_bytes() != archive.read(member):
                    raise FileExistsError(f'Fichier différent déjà présent : {target}. Restauration arrêtée avant écriture.')
            for member in members:
                target = (PROJECT / member.filename).resolve()
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(member))
        print('Sauvegarde restaurée ; les adaptateurs seront vérifiés à la cellule suivante.')
    else:
        print('Aucune archive d’adaptateurs téléversée. Recherche des fichiers déjà présents à la cellule suivante.')
    ''').strip()
    setup = next(i for i, c in enumerate(notebook['cells']) if c.get('id') == 'rapid-01')
    notebook['cells'].insert(setup + 1, {'cell_type': 'code', 'id': 'vscode-restore-adapters',
        'metadata': {}, 'execution_count': None, 'outputs': [], 'source': restore.splitlines(keepends=True)})
    ast.parse(restore)
    notebook['metadata']['colab']['name'] = destination.name
    destination.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{destination}: {len(notebook["cells"])} cellules, transferts VS Code adaptés.')


if __name__ == '__main__':
    main()
