import contextlib
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from zellige_lora.runner import stream_command
from zellige_lora.train import progress_line, resolve_revision, validate_config

ROOT = Path(__file__).resolve().parents[1]


class FastStudyTests(unittest.TestCase):
    def test_fast_grid_preserves_effective_batch_and_requirements(self):
        slow = json.loads((ROOT / 'configs/experiment.json').read_text())
        fast = json.loads((ROOT / 'configs/experiment_fast.json').read_text())
        validate_config(fast, fast['ranks'], fast['checkpoints'])
        self.assertEqual(fast['batch_size'] * fast['gradient_accumulation_steps'],
                         slow['batch_size'] * slow['gradient_accumulation_steps'])
        self.assertEqual(fast['ranks'], [4, 8, 16])
        self.assertEqual(fast['checkpoints'], [125, 250])
        self.assertEqual(len(fast['ranks']) * max(fast['checkpoints']), 750)
        for field in ('resolution', 'model_id', 'revision', 'seed', 'learning_rate',
                      'evaluation_seeds', 'evaluation_scales', 'mixed_precision'):
            self.assertEqual(fast[field], slow[field])

    def test_commit_revision_needs_no_hub_request(self):
        hub = types.ModuleType('huggingface_hub')
        hub.model_info = Mock(return_value=types.SimpleNamespace(sha='resolved'))
        with patch.dict(sys.modules, {'huggingface_hub': hub}):
            self.assertEqual(resolve_revision('model', 'a' * 40), 'a' * 40)
            hub.model_info.assert_not_called()
            self.assertEqual(resolve_revision('model', 'main'), 'resolved')
            hub.model_info.assert_called_once_with('model', revision='main')

    def test_progress_estimates_remaining_rank_time(self):
        line = progress_line(8, 25, 250, 0.1, 40)
        self.assertIn('1.60 s/étape', line)
        self.assertIn('6.0 min', line)

    def test_streams_both_outputs_and_propagates_failure(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            stream_command([sys.executable, '-u', '-c',
                            'import sys; print("progress"); print("diagnostic", file=sys.stderr)'], ROOT)
        self.assertIn('progress', output.getvalue())
        self.assertIn('diagnostic', output.getvalue())
        with self.assertRaises(subprocess.CalledProcessError):
            stream_command([sys.executable, '-c', 'raise SystemExit(7)'], ROOT)

    def test_interrupt_stops_child(self):
        child = MagicMock()
        child.__enter__.return_value = child
        child.stdout.__iter__.side_effect = KeyboardInterrupt
        child.poll.return_value = None
        with patch('zellige_lora.runner.subprocess.Popen', return_value=child):
            with self.assertRaises(KeyboardInterrupt):
                stream_command(['placeholder'], ROOT)
        child.terminate.assert_called_once()
        child.wait.assert_called_once_with(timeout=10)

    def test_paste_cell_works_with_existing_project_and_preserves_old_config(self):
        cell = (ROOT / 'scripts/colab_fast_cell.py').read_text(encoding='utf-8')
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            (project / 'configs').mkdir()
            original = (ROOT / 'configs/experiment.json').read_text()
            (project / 'configs/experiment.json').write_text(original)
            child = MagicMock()
            child.__enter__.return_value = child
            child.stdout = ['r=4 step=25/250\n']
            child.wait.return_value = 0
            namespace = {'PROJECT': project}
            with patch('subprocess.Popen', return_value=child) as launch, contextlib.redirect_stdout(io.StringIO()):
                exec(compile(cell, 'colab_fast_cell.py', 'exec'), namespace)
            self.assertEqual(launch.call_count, 3)
            self.assertEqual([call.args[0][-1] for call in launch.call_args_list], ['4', '8', '16'])
            self.assertEqual(json.loads(namespace['CONFIG_FAST'].read_text())['checkpoints'], [125, 250])
            self.assertTrue(namespace['STUDY'].is_relative_to(project / 'runs'))
            self.assertEqual((project / 'configs/experiment.json').read_text(), original)


if __name__ == '__main__':
    unittest.main()
