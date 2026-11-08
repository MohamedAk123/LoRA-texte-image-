import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image
from zellige_lora.common import read_jsonl, sha256, write_json, write_jsonl
from zellige_lora.resume_generation import generation_jobs, resume


class ResumeTests(unittest.TestCase):
    def test_resume_preserves_valid_images_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'data'
            data.mkdir()
            write_json(data / 'dataset_info.json', {})
            output = root / 'generated'
            output.mkdir()
            saved = {'experiment': {'evaluation_seeds': [1, 2], 'evaluation_scales': [1.0]},
                     'adapter_paths': [], 'prompts': [{'id': 'p', 'set': 'validation', 'prompt': 'test'}],
                     'expected_images': 2, 'dataset_info_sha256': sha256(data / 'dataset_info.json')}
            write_json(output / 'generation_config.json', saved)
            jobs = generation_jobs(saved)
            first, second = list(jobs)
            Image.new('RGB', (8, 8), 'red').save(output / first)
            original = (output / first).read_bytes()
            write_jsonl(output / 'images.jsonl', [{**jobs[first][1], 'seconds': 1, 'safety_filtered': False, 'sha256': sha256(output / first)}])
            with patch('zellige_lora.resume_generation.verify_dataset'), \
                 patch('zellige_lora.resume_generation.load_pipeline', return_value=MagicMock()) as load, \
                 patch('zellige_lora.resume_generation.render', return_value=(Image.new('RGB', (8, 8), 'blue'), 1, False)) as render, \
                 contextlib.redirect_stdout(io.StringIO()):
                resume(output, data)
                self.assertEqual(render.call_count, 1)
                self.assertEqual((output / first).read_bytes(), original)
                self.assertTrue((output / second).exists())
                self.assertEqual(len(read_jsonl(output / 'images.jsonl')), 2)
                resume(output, data)
                self.assertEqual(load.call_count, 1)
                (output / first).write_bytes(b'corrupted')
                with self.assertRaisesRegex(ValueError, 'altérée'):
                    resume(output, data)
                self.assertFalse((output / '.resume.lock').exists())


if __name__ == '__main__':
    unittest.main()
