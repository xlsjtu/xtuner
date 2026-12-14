"""Loss conservation and repeated restart at actual token-window boundaries."""

import unittest

from xtuner.v1.datasets.interntrain.v4 import v4_windowing as w


class WindowTests(unittest.TestCase):
    def test_all_tokens_and_cross_window_targets_survive(self):
        ids = list(range(40009))
        labels = [token if i % 5 else -100 for i, token in enumerate(ids[1:])] + [-100]
        encoded = dict(input_ids=ids, labels=labels)
        parts = list(w.windows(encoded, 8192))
        self.assertEqual(len(parts), 5)
        for key in encoded:
            self.assertEqual(sum((data[key] for data, _ in parts), []), encoded[key])
        self.assertEqual(parts[0][0]["labels"][-1], labels[8191])
        for index, (_, cursor) in enumerate(parts):
            self.assertEqual(list(w.windows(encoded, 8192, resume=cursor)), parts[index:])
        metrics = w.window_metrics(encoded, 8192)
        self.assertEqual(metrics["dropped_input_token_count"], 0)
        self.assertEqual(metrics["retained_loss_token_count"], sum(v != -100 for v in labels))

    def test_rejects_changed_input_or_window_size_on_resume(self):
        encoded = dict(input_ids=[1, 2, 3, 4], labels=[2, -100, 4, -100])
        cursor = list(w.windows(encoded, 2))[1][1]
        with self.assertRaisesRegex(ValueError, "policy_changed"):
            list(w.windows(encoded, 3, resume=cursor))
        encoded["labels"][0] = -100
        with self.assertRaisesRegex(ValueError, "policy_changed"):
            list(w.windows(encoded, 2, resume=cursor))

    def test_unsupervised_windows_are_kept(self):
        encoded = dict(input_ids=list(range(10)), labels=[-100] * 8 + [9, -100])
        self.assertEqual(len(list(w.windows(encoded, 4))), 3)
        self.assertEqual(w.window_metrics(encoded, 4)["dropped_window_count"], 0)


if __name__ == "__main__":
    unittest.main()
