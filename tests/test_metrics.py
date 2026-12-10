import pytest

from dronedet.metrics import (
    Score,
    iou,
    match_image,
    score_at_thresholds,
    size_bucket,
    yolo_label_to_boxes,
)


def test_iou_basics():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_size_buckets():
    assert size_bucket((0, 0, 10, 10)) == "small"
    assert size_bucket((0, 0, 31, 31)) == "small"
    assert size_bucket((0, 0, 32, 32)) == "medium"
    assert size_bucket((0, 0, 95, 95)) == "medium"
    assert size_bucket((0, 0, 96, 96)) == "large"


def test_match_counts_duplicates_as_false_positives():
    gts = [(0, 0, 10, 10)]
    preds = [((0, 0, 10, 10), 0.9), ((1, 1, 10, 10), 0.8)]
    tp, fp, matched = match_image(preds, gts)
    assert (tp, fp, matched) == (1, 1, [True])


def test_match_highest_score_claims_first():
    gts = [(0, 0, 10, 10)]
    preds = [((0, 0, 6, 10), 0.3), ((0, 0, 10, 10), 0.9)]
    tp, fp, _ = match_image(preds, gts)
    assert (tp, fp) == (1, 1)


def test_match_respects_iou_threshold():
    tp, fp, matched = match_image([((5, 5, 15, 15), 0.9)], [(0, 0, 10, 10)], iou_thr=0.5)
    assert (tp, fp, matched) == (0, 1, [False])


def test_score_totals_and_false_alarms():
    s = Score()
    s.add([((0, 0, 10, 10), 0.9)], [(0, 0, 10, 10), (50, 50, 200, 200)])  # 1 hit, 1 miss
    s.add([((0, 0, 5, 5), 0.5)], [])  # false alarm on an empty image
    s.add([], [])  # correctly empty
    d = s.as_dict()
    assert (d["true_positives"], d["false_positives"], d["missed"]) == (1, 1, 1)
    assert d["precision"] == 0.5 and d["recall"] == 0.5 and d["f1"] == 0.5
    assert d["empty_images"] == 2 and d["false_alarm_images"] == 1
    assert d["recall_by_size"] == {"small": 1.0, "medium": None, "large": 0.0}


def test_empty_score_is_zero_not_crash():
    d = Score().as_dict()
    assert d["precision"] == 0.0 and d["recall"] == 0.0 and d["f1"] == 0.0


def test_thresholds_trade_recall_for_precision():
    gts = [(0, 0, 10, 10)]
    records = [([((0, 0, 10, 10), 0.3), ((50, 50, 60, 60), 0.2)], gts)]
    scores = score_at_thresholds(records, (0.1, 0.25, 0.5))
    assert scores[0.1].as_dict()["precision"] == 0.5
    assert scores[0.25].as_dict()["precision"] == 1.0
    assert scores[0.5].as_dict()["recall"] == 0.0


def test_yolo_label_parsing():
    boxes = yolo_label_to_boxes("0 0.5 0.5 0.2 0.4\n\nbad line\n", 100, 200)
    assert boxes == [pytest.approx((40.0, 60.0, 60.0, 140.0))]
