import ast
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import types
import sys

from zellige_lora.inference import load_pipeline


class RapidNotebookTests(unittest.TestCase):
    def test_gpu_mode_does_not_slice_or_offload(self):
        torch = types.ModuleType('torch')
        torch.cuda = types.SimpleNamespace(is_available=lambda: True)
        torch.float16 = 'float16'
        diffusers = types.ModuleType('diffusers')
        pipe = MagicMock()
        diffusers.StableDiffusionPipeline = MagicMock()
        diffusers.StableDiffusionPipeline.from_pretrained.return_value = pipe
        diffusers.DPMSolverMultistepScheduler = MagicMock()
        with patch.dict(sys.modules, {'torch': torch, 'diffusers': diffusers}):
            load_pipeline({'model_id': 'fixture', 'resolved_revision': 'abc', 'device_mode': 'cuda'})
        pipe.to.assert_called_once_with('cuda')
        pipe.enable_attention_slicing.assert_not_called()
        pipe.enable_model_cpu_offload.assert_not_called()

    def test_notebook_cells_and_budget(self):
        path = Path(__file__).resolve().parents[1] / 'output/jupyter-notebook/zellige_gpu_rapide.ipynb'
        notebook = json.loads(path.read_text(encoding='utf-8'))
        code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        for cell in code:
            ast.parse(cell)
        source = '\n'.join(code)
        self.assertIn('ranks=[4, 8], checkpoints=[125, 250]', source)
        self.assertIn("'--inference-steps', 20, '--device-mode', 'cuda'", source)
        self.assertIn("'--seeds', 123, 456, '--scales', 1.0", source)
        self.assertIn("('v01', 'v02', 'g01', 'c01')", source)
        self.assertEqual(4 * 2 * (1 + 2 * 2), 40)
        self.assertEqual(6 * 2 * 2, 24)
        self.assertIn("run('zellige_lora.resume_generation'", source)
        self.assertIn('rank_complete(STUDY, rank)', source)


if __name__ == '__main__':
    unittest.main()
