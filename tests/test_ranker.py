import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from neural_utils import pad_batch
    from train_ranker import group_loss, group_scores, groups, pack


@unittest.skipIf(torch is None, "PyTorch is required for neural model tests")
class RankerTests(unittest.TestCase):
    def test_listwise_loss_and_duplicate_span_scores(self):
        logits = torch.tensor([2.0, -1.0, 2.0], requires_grad=True)
        loss = group_loss(logits, [1, 0, 1])
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertLess(float(loss), float(group_loss(logits, [0, 0, 0])))
        scores = group_scores(logits.detach(), ["10", "5", "10"])
        self.assertAlmostEqual(scores[0], scores[2])
        self.assertGreater(scores[0], scores[1])

    def test_groups(self):
        dialog_groups = groups([(0, {}), (0, {}), (2, {})])
        self.assertEqual(dialog_groups, [(0, [0, 1]), (2, [2])])
        self.assertEqual(len(list(pack(dialog_groups, 2))), 2)

    def test_padding(self):
        z = pad_batch(
            [
                {"input_ids": [1, 2], "attention_mask": [1, 1]},
                {"input_ids": [4], "attention_mask": [1]},
            ],
            0,
            torch.device("cpu"),
        )
        self.assertEqual(z["input_ids"].shape, (2, 8))
        self.assertEqual(z["attention_mask"].sum().item(), 3)


if __name__ == "__main__":
    unittest.main()
