"""CPU tests in seconds: python -m unittest test_tiny_audio"""
import unittest

import numpy as np
import torch

import audit_audio
import make_tiny_sfx
import tiny_audio_ddpm as audio

torch.set_num_threads(2)


def clips(name, n, seed):
    rng = np.random.default_rng(seed)
    return [make_tiny_sfx.make_one(rng, name) for _ in range(n)]


class AudioTests(unittest.TestCase):
    def test_perfect_prediction_brings_the_clip_back(self):
        clip = torch.tensor(clips("ping", 1, 0)[0], dtype=torch.float32)[None, None]
        diff = audio.Diffusion(64, torch.device("cpu"))
        def perfect(target, gain):
            def predict(x, t, y):
                a = diff.abar[t][:, None, None]
                return diff.make_target(target, clip * gain, t, (x - a.sqrt() * clip * gain) / (1 - a).sqrt())
            return predict
        for target in ("noise", "velocity"):
            for gain in (1.0, 8.0):
                made = audio.sample(perfect(target, gain), diff, 1, 2, torch.device("cpu"), 0, 1.0, target, gain)
                self.assertLess(np.abs(made - clip.numpy()[0]).max(), .02)
        # Halfway down the schedule, one step with the wrong reading lands somewhere else.
        torch.manual_seed(0)
        level, noise = 32, torch.randn_like(clip)
        x = diff.mix(clip, torch.tensor([level]), noise)
        right, wrong = (diff.step_back(read_as, x, level, noise, 1.0, 0 * noise) for read_as in ("noise", "velocity"))
        self.assertGreater((right - wrong).abs().max().item(), .02)

    def test_network_shapes_and_labels(self):
        net = audio.TinyUNet([1, 2, 4, 8, 16, 32]).eval()
        x = torch.randn(2, 1, audio.LENGTH)
        with torch.no_grad():
            thump, ping = (net(x, torch.tensor([5, 5]), torch.tensor([k, k])) for k in (0, 1))
        self.assertEqual(thump.shape, x.shape)
        self.assertFalse(torch.equal(thump, ping))
        self.assertGreater(audio.reach(net), audio.LENGTH)
        self.assertLess(audio.reach(audio.TinyUNet([1, 2, 4, 8])), audio.LENGTH / 2)

    def test_audit_tells_real_classes_apart_and_noise_from_pings(self):
        train = [np.stack([audit_audio.features(x) for x in clips(name, 40, 1)]) for name in audit_audio.CLASSES]
        labels = np.repeat(np.arange(3), 40)
        classify = audit_audio.fit_classifier(np.concatenate(train), labels)
        fresh = np.stack([audit_audio.features(x) for name in audit_audio.CLASSES for x in clips(name, 20, 2)])
        self.assertGreater((classify(fresh) == np.repeat(np.arange(3), 20)).mean(), .97)
        noise = np.random.default_rng(3).normal(size=(20, 8192)) * .1
        self.assertFalse((classify(np.stack([audit_audio.features(x) for x in noise])) == 1).any())


if __name__ == "__main__":
    unittest.main()
