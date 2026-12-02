import unittest

import torch

from longread_quality.model import BASE_PAD, QUALITY_PAD, ModelConfig, QualityTransformer


def _model(variant="A", window=3):
    torch.manual_seed(17)
    return QualityTransformer(ModelConfig(
        d_model=16,
        num_heads=2,
        num_layers=2,
        feedforward_dim=24,
        window=window,
        chunk_size=5,
        variant=variant,
        base_radius=2,
        summary_dim=8,
        summary_heads=2,
        summary_layers=2,
        summary_history=2,
    ))


def _batch():
    lengths = torch.tensor([16, 7])
    positions = torch.arange(16)[None, :]
    padding = positions >= lengths[:, None]
    bases = torch.randint(0, 5, (2, 16)).masked_fill(padding, BASE_PAD)
    qualities = torch.randint(0, 94, (2, 16)).masked_fill(padding, QUALITY_PAD)
    return bases, qualities, lengths


class LongReadModelTests(unittest.TestCase):
    def test_incremental_logits_match_teacher_forcing_across_block_boundaries(self):
        for variant, window in (("A", 3), ("B", 7), ("C", 3), ("D", 3), ("A", 1)):
            with self.subTest(variant=variant, window=window), torch.no_grad():
                model = _model(variant, window).eval()
                bases, qualities, lengths = _batch()
                expected = model(bases, qualities, lengths)
                state = model.start_read(bases, lengths)
                predictions = []
                for index in range(bases.shape[1]):
                    predictions.append(model.predict_step(state))
                    model.advance(state, qualities[:, index])
                actual = torch.stack(predictions, dim=1)
                mask = torch.arange(bases.shape[1])[None, :] < lengths[:, None]
                torch.testing.assert_close(actual[mask], expected[mask], atol=2e-6, rtol=2e-5)
                for cache in state.layers:
                    self.assertEqual(cache.keys.shape[2], window)
                if variant == "D":
                    self.assertEqual(len(state.block.band_distributions), 2)

    def test_future_quality_cannot_change_prediction_including_at_block_start(self):
        for variant in ("A", "C", "D"):
            with self.subTest(variant=variant), torch.no_grad():
                model = _model(variant).eval()
                bases, qualities, lengths = _batch()
                changed = qualities.clone()
                changed[0, 5:] = (changed[0, 5:] + 1) % 94
                expected = model(bases, qualities, lengths)
                actual = model(bases, changed, lengths)
                torch.testing.assert_close(actual[0, :6], expected[0, :6], atol=0, rtol=0)
                self.assertGreater((actual[0, 6:] - expected[0, 6:]).abs().max().item(), 0)

    def test_completed_block_context_reaches_beyond_local_window(self):
        for variant in ("A", "C", "D"):
            with self.subTest(variant=variant), torch.no_grad():
                model = _model(variant, window=1).eval()
                bases, qualities, lengths = _batch()
                changed = qualities.clone()
                changed[0, 1] = (changed[0, 1] + 23) % 94
                expected = model(bases, qualities, lengths)[0, 5]
                actual = model(bases, changed, lengths)[0, 5]
                difference = (actual - expected).abs().max().item()
                if variant == "A":
                    self.assertEqual(difference, 0)
                else:
                    self.assertGreater(difference, 1e-6)

    def test_bounded_training_base_context_matches_complete_read(self):
        model = _model()
        bases, qualities, lengths = _batch()
        with torch.no_grad():
            expected = model(bases, qualities, lengths)
            state = model.start_training(lengths)
            chunks = []
            for first, end in ((0, 3), (3, 5), (5, 10), (10, 15), (15, 16)):
                radius = model.config.base_radius
                positions = torch.arange(first - radius, end + radius)
                context = bases[:, positions.clamp(0, bases.shape[1] - 1)]
                context[:, positions < 0] = BASE_PAD
                context[:, positions >= bases.shape[1]] = BASE_PAD
                chunks.append(model.forward_chunk(state, qualities[:, first:end], base_context=context))
            torch.testing.assert_close(torch.cat(chunks, dim=1), expected, atol=2e-6, rtol=2e-5)

    def test_learned_context_gets_gradients_after_detaching_local_history(self):
        model = _model("D")
        bases, qualities, lengths = _batch()
        state = model.start_read(bases, lengths)
        model.forward_chunk(state, qualities[:, :5]).square().mean().backward()
        self.assertIsNone(model.context.quality_embedding.weight.grad)
        model.zero_grad(set_to_none=True)
        model.detach_state(state)
        model.forward_chunk(state, qualities[:, 5:10]).square().mean().backward()
        for module in (model.context.quality_embedding, model.context.pool_projection, model.context.encoder):
            self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                                for parameter in module.parameters()))


if __name__ == "__main__":
    unittest.main()
