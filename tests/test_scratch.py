import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from landcover.data import image_transform
from landcover.labels import CLASSES
from landcover.models import LandcoverCNN
from landcover.predict import load_predictor


class ScratchModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_all_layers_train_and_convolution_weights_change(self):
        torch.manual_seed(11)
        model = LandcoverCNN()
        before = model.features[0].weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        logits = model(torch.randn(4, 3, 32, 32))
        self.assertEqual(tuple(logits.shape), (4, 5))
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 3])).backward()
        for name, parameter in model.named_parameters():
            self.assertTrue(parameter.requires_grad, name)
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        optimizer.step()
        self.assertFalse(torch.equal(before, model.features[0].weight))

    def test_checkpoint_inference_never_loads_pretrained_backbone(self):
        torch.manual_seed(11)
        model = LandcoverCNN().eval()
        image = Image.new('RGB', (32, 32), (30, 120, 60))
        with torch.inference_mode():
            expected = model(image_transform(32, 'rgb_half')(image).unsqueeze(0)).softmax(1)[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'custom.pt'
            torch.save({'model': 'custom_cnn', 'classes': list(CLASSES),
                        'split_seed': 417, 'image_size': 32, 'normalization': 'rgb_half',
                        'model_state': model.state_dict()}, path)
            with patch('landcover.predict.build_backbone', side_effect=AssertionError('Pretrained called')):
                classify = load_predictor(path, 'cpu')
                scores = classify(image)
                self.assertEqual(classify.model_name, 'custom_cnn')
                self.assertEqual(len(scores), 5)
                for score in scores:
                    i = list(CLASSES).index(score['label'])
                    self.assertAlmostEqual(score['diem_softmax'], expected[i].item(), places=6)
                with self.assertRaises(ValueError):
                    classify(image, top_k=6)

    def test_scratch_normalization_uses_fixed_rgb_range(self):
        transform = image_transform(32, 'rgb_half')
        self.assertTrue(torch.equal(transform(Image.new('RGB', (10, 10), 'black')), -torch.ones(3, 32, 32)))
        self.assertTrue(torch.equal(transform(Image.new('RGB', (10, 10), 'white')), torch.ones(3, 32, 32)))


if __name__ == '__main__':
    unittest.main()
