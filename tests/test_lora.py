"""Offline integration test on a tiny random UNet; not a trained zellige model."""
import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("diffusers", "peft", "accelerate")), "Dépendances ML facultatives absentes")
class LoRAIntegrationTests(unittest.TestCase):
    def test_only_adapters_change_and_weights_round_trip(self):
        import torch
        from diffusers import UNet2DConditionModel, StableDiffusionPipeline
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft import LoraConfig
        from peft.utils import get_peft_model_state_dict
        from safetensors.torch import load_file

        torch.set_num_threads(2)
        torch.manual_seed(42)
        model = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4,
            layers_per_block=1, block_out_channels=(16, 32), norm_num_groups=8,
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=16, attention_head_dim=4)
        model.requires_grad_(False)
        model.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
        frozen = {name: parameter.detach().clone() for name, parameter in model.named_parameters() if not parameter.requires_grad}
        adapters_before = {name: parameter.detach().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
        self.assertTrue(all("lora_" in name for name in adapters_before))
        optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-3)
        latents, text = torch.randn(1, 4, 8, 8), torch.randn(1, 8, 16)
        prediction = model(latents, torch.tensor([10]), encoder_hidden_states=text).sample
        loss = (prediction - torch.randn_like(prediction)).square().mean()
        loss.backward()
        optimizer.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(not torch.equal(adapters_before[name], parameter) for name, parameter in model.named_parameters() if parameter.requires_grad))
        self.assertTrue(all(torch.equal(frozen[name], parameter) for name, parameter in model.named_parameters() if not parameter.requires_grad))
        model.eval()
        expected = model(latents, torch.tensor([10]), encoder_hidden_states=text).sample.detach()
        with tempfile.TemporaryDirectory() as folder:
            state = convert_state_dict_to_diffusers(get_peft_model_state_dict(model))
            StableDiffusionPipeline.save_lora_weights(folder, unet_lora_layers=state, safe_serialization=True)
            saved = load_file(str(Path(folder) / "pytorch_lora_weights.safetensors"))
            self.assertEqual(len(saved), len(state))
            loaded, _ = StableDiffusionPipeline.lora_state_dict(folder)
            model.delete_adapters("default")
            StableDiffusionPipeline.load_lora_into_unet(loaded, network_alphas=None, unet=model, adapter_name="reloaded")
            model.eval()
            actual = model(latents, torch.tensor([10]), encoder_hidden_states=text).sample.detach()
            self.assertTrue(torch.allclose(expected, actual, atol=1e-5))
            model.set_adapters("reloaded", weights=0.0)
            zero = model(latents, torch.tensor([10]), encoder_hidden_states=text).sample.detach()
            model.disable_adapters()
            base = model(latents, torch.tensor([10]), encoder_hidden_states=text).sample.detach()
            self.assertTrue(torch.allclose(base, zero, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
