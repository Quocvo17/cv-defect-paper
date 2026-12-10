import unittest

import numpy as np

from dataset import assign_chunks
from evaluation import as_coco, coco_box, compute_metrics
from temporal import TemporalEMA


class ExperimentTests(unittest.TestCase):
    def test_chunks_keep_time_order_and_isolate_splits(self):
        self.assertEqual(
            list(assign_chunks(reversed(range(10)), 2)),
            list(enumerate(["train"] * 4 + ["gap"] * 2 + ["val"] + ["gap"] * 2 + ["test"])),
        )

    def test_temporal_ema_matches_by_class_and_resets_between_runs(self):
        ema = TemporalEMA()
        original = np.array([[.1, .1, .5, .5], [.1, .1, .5, .5]])
        shifted = original + .02
        labels = np.array([0, 1])
        ema.update("a", 1, (original, np.array([.8, .2]), labels))
        boxes, scores, _ = ema.update("a", 2, (shifted, np.array([.5, .6]), labels))
        np.testing.assert_allclose(boxes, .7 * shifted + .3 * original)
        np.testing.assert_allclose(scores, [.59, .48])
        for video, frame in (("a", 4), ("b", 5)):
            boxes, scores, _ = ema.update(video, frame, (original, np.array([.3, .4]), labels))
            np.testing.assert_allclose(boxes, original)
            np.testing.assert_allclose(scores, [.3, .4])

    def test_metrics_use_macro_precision_and_score_cutoff(self):
        image = dict(id=1, width=1280, height=720)
        annotations = [dict(coco_box(image, [.1, .1, .4, .4], 0), id=1),
                       dict(coco_box(image, [.6, .6, .9, .9], 1), id=2)]
        truth = as_coco(dict(images=[image], annotations=annotations,
                             categories=[dict(id=1), dict(id=2)]))
        detections = [dict(annotations[0], score=.9), dict(annotations[1], score=.2)]
        metrics = compute_metrics(truth, detections)
        self.assertAlmostEqual(metrics["mAP@0.5"], 1)
        self.assertAlmostEqual(metrics["mAP@0.5:0.95"], 1)
        self.assertEqual(metrics["Precision"], .5)
        self.assertEqual(metrics["Recall"], .5)


if __name__ == "__main__":
    unittest.main()
