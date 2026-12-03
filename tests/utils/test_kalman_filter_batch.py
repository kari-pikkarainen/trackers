# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Unit tests for the batched Kalman filter / state-estimator updates."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import supervision as sv

from trackers import (
    BoTSORTTracker,
    ByteTrackTracker,
    CBIoUTracker,
    McByteTracker,
    OCSORTTracker,
    SORTTracker,
)
from trackers.core.base import BaseTracker
from trackers.core.botsort.tracklet import BoTSORTTracklet
from trackers.core.bytetrack.tracklet import ByteTrackTracklet
from trackers.core.mcbyte.tracklet import McByteTracklet
from trackers.core.ocsort.tracklet import OCSORTTracklet
from trackers.core.sort.tracklet import SORTTracklet
from trackers.utils import state_representations
from trackers.utils.base_tracklet import BaseTracklet
from trackers.utils.kalman_filter import KalmanFilter
from trackers.utils.predict_timing import FIXED_RATE_TIMING, PredictTiming
from trackers.utils.state_representations import XYXYStateEstimator


def _make_filters(count: int, rng: np.random.Generator) -> list[KalmanFilter]:
    """Return `count` independent 8-state / 4-measurement filters."""
    filters = []
    for _ in range(count):
        kf = KalmanFilter(dim_x=8, dim_z=4)
        kf.state = rng.normal(size=(8, 1))
        kf.state_covariance = np.eye(8) + rng.normal(scale=0.01, size=(8, 8))
        # A nonzero observation matrix gives a nonzero Kalman gain, so the batched correction and
        # the Joseph covariance update are exercised instead of leaving the state untouched.
        kf.observation_mtx = np.hstack([np.eye(4), np.zeros((4, 4))])
        filters.append(kf)
    return filters


def test_update_batch_matches_single_updates() -> None:
    """Batched and individual updates end in bit-identical states and covariances."""
    rng = np.random.default_rng(0)
    filters = _make_filters(5, rng)
    measurements = [rng.normal(size=(4, 1)) for _ in filters]
    expected = copy.deepcopy(filters)

    for kf, z in zip(expected, measurements):
        kf.update(z)
    KalmanFilter.update_batch(filters, measurements)

    for batched, single in zip(filters, expected):
        np.testing.assert_array_equal(batched.state, single.state)
        np.testing.assert_array_equal(batched.state_covariance, single.state_covariance)


def test_update_batch_length_mismatch_raises() -> None:
    """A measurement count that does not match the filter count is rejected."""
    rng = np.random.default_rng(1)
    filters = _make_filters(2, rng)

    with pytest.raises(ValueError, match="same length"):
        KalmanFilter.update_batch(filters, [rng.normal(size=(4, 1))])


def test_update_batch_rejects_different_models() -> None:
    """Filters whose measurement noise differs are not silently batched together."""
    rng = np.random.default_rng(2)
    filters = _make_filters(2, rng)
    filters[1].measurement_noise = filters[1].measurement_noise * 2.0
    measurements = [rng.normal(size=(4, 1)) for _ in filters]

    with pytest.raises(ValueError, match="same model"):
        KalmanFilter.update_batch(filters, measurements)


def test_update_batch_can_skip_model_check() -> None:
    """The fast path skips the model comparison but keeps the algebra unchanged."""
    rng = np.random.default_rng(3)
    filters = _make_filters(3, rng)
    measurements = [rng.normal(size=(4, 1)) for _ in filters]
    expected = copy.deepcopy(filters)

    for kf, z in zip(expected, measurements):
        kf.update(z)
    KalmanFilter.update_batch(filters, measurements, check_models=False)

    for batched, single in zip(filters, expected):
        np.testing.assert_array_equal(batched.state, single.state)
        np.testing.assert_array_equal(batched.state_covariance, single.state_covariance)


def test_filter_batch_preserves_filter_update_override() -> None:
    """Direct batched filter updates invoke custom correction methods."""
    calls: list[int] = []

    class CountingFilter(KalmanFilter):
        def update(self, z: np.ndarray | None) -> None:
            calls.append(1)
            super().update(z)

    kf = CountingFilter(dim_x=8, dim_z=4)
    KalmanFilter.update_batch([kf], [np.ones((4, 1))])

    assert calls == [1]


def test_estimator_update_batch_matches_individual_updates() -> None:
    """Estimator-level batching matches one `update` call per estimator."""
    boxes = [np.array([10.0, 20.0, 40.0, 80.0]) + i for i in range(3)]
    estimators = [XYXYStateEstimator(box) for box in boxes]
    expected = copy.deepcopy(estimators)

    for estimator, box in zip(expected, boxes):
        estimator.update(box + 1.0)
    XYXYStateEstimator.update_batch(estimators, [box + 1.0 for box in boxes])

    for batched, single in zip(estimators, expected):
        np.testing.assert_array_equal(batched.kf.state, single.kf.state)
        np.testing.assert_array_equal(batched.kf.state_covariance, single.kf.state_covariance)


def test_estimator_update_batch_mixed_types_fall_back() -> None:
    """A mixed estimator list is still updated, one estimator at a time."""
    boxes = [np.array([10.0, 20.0, 40.0, 80.0]), np.array([15.0, 25.0, 45.0, 85.0])]

    class OtherEstimator(XYXYStateEstimator):
        pass

    estimators = [XYXYStateEstimator(boxes[0]), OtherEstimator(boxes[1])]
    expected = copy.deepcopy(estimators)

    for estimator, box in zip(expected, boxes):
        estimator.update(box + 2.0)
    XYXYStateEstimator.update_batch(estimators, [box + 2.0 for box in boxes])

    for updated, single in zip(estimators, expected):
        np.testing.assert_array_equal(updated.kf.state, single.kf.state)


def test_estimator_update_batch_keeps_each_measurement_noise() -> None:
    """Estimators with different measurement noise are batched, each with its own noise."""
    boxes = [np.array([10.0, 20.0, 40.0, 80.0]) + i for i in range(3)]
    estimators = [XYXYStateEstimator(box) for box in boxes]
    estimators[1].set_kf_covariances(measurement_noise=estimators[1].kf.measurement_noise * 2.0)
    expected = copy.deepcopy(estimators)

    for estimator, box in zip(expected, boxes):
        estimator.update(box + 3.0)
    XYXYStateEstimator.update_batch(estimators, [box + 3.0 for box in boxes])

    for batched, single in zip(estimators, expected):
        np.testing.assert_array_equal(batched.kf.state, single.kf.state)
        np.testing.assert_array_equal(batched.kf.state_covariance, single.kf.state_covariance)


def test_estimator_update_batch_falls_back_when_update_is_overridden() -> None:
    """An estimator subclass that overrides `update` keeps its override."""
    boxes = [np.array([10.0, 20.0, 40.0, 80.0]), np.array([12.0, 22.0, 42.0, 82.0])]
    calls: list[int] = []

    class CountingEstimator(XYXYStateEstimator):
        def update(self, bbox: np.ndarray | None) -> None:
            calls.append(1)
            super().update(bbox)

    estimators = [CountingEstimator(box) for box in boxes]
    XYXYStateEstimator.update_batch(estimators, [box + 1.0 for box in boxes])

    assert len(calls) == len(estimators)


@pytest.mark.parametrize(
    "tracker_class", [pytest.param(SORTTracker, id="sort"), pytest.param(ByteTrackTracker, id="byte")]
)
def test_tracker_calls_custom_filter_update(tracker_class: type) -> None:
    """Matched observations retain custom filter corrections in both tracker flows."""
    calls: list[int] = []

    class CountingFilter(KalmanFilter):
        def update(self, z: np.ndarray | None) -> None:
            calls.append(1)
            super().update(z)

    class CustomEstimator(XYXYStateEstimator):
        def _create_filter(self, bbox: np.ndarray) -> KalmanFilter:
            kf = super()._create_filter(bbox)
            kf.__class__ = CountingFilter
            return kf

    tracker = tracker_class(state_estimator_class=CustomEstimator)
    detections = sv.Detections(xyxy=np.array([[10.0, 20.0, 40.0, 80.0]]), confidence=np.array([0.9]))
    tracker.update(detections)
    tracker.update(detections)

    assert calls == [1]


def test_tracklet_batch_preserves_botsort_update() -> None:
    """The inherited batch method performs BoT-SORT's observation bookkeeping."""
    box = np.array([10.0, 20.0, 40.0, 80.0])
    tracklet = BoTSORTTracklet(box)
    BoTSORTTracklet.update_batch([tracklet], [box + 1])

    assert tracklet.number_of_successful_updates == 2


def test_tracklet_batch_preserves_sort_subclass_update() -> None:
    """A SORT tracklet override keeps its own observation behavior."""
    calls: list[int] = []

    class CustomTracklet(SORTTracklet):
        def update(self, bbox: np.ndarray) -> None:
            calls.append(1)
            super().update(bbox)

    box = np.array([10.0, 20.0, 40.0, 80.0])
    tracklet = CustomTracklet(box)
    CustomTracklet.update_batch([tracklet], [box + 1])

    assert calls == [1]


def _track_moving_boxes(tracker: BaseTracker) -> list[Any]:
    """Return IDs, boxes and filter states for 12 moving boxes with gaps."""
    rng = np.random.default_rng(0)
    corners = np.arange(12)[:, None] * 90.0 + np.array([[20.0, 30.0]])
    results = []
    for frame in range(14):
        corners = corners + rng.normal(2.0, 1.0, size=corners.shape)
        visible = rng.random(12) > (0.5 if frame == 6 else 0.1)
        boxes = np.hstack([corners, corners + rng.uniform(40.0, 80.0, size=corners.shape)])[visible]
        detections = sv.Detections(xyxy=boxes, confidence=rng.uniform(0.3, 1.0, size=len(boxes)))
        tracked = tracker.update(detections)
        results += [tracked.xyxy, tracked.tracker_id]
        for track in tracker.tracks:
            results += [track.state_estimator.kf.state.copy(), track.state_estimator.kf.state_covariance.copy()]
    return results


@pytest.mark.parametrize(
    "tracker_class", [SORTTracker, ByteTrackTracker, OCSORTTracker, BoTSORTTracker, CBIoUTracker, McByteTracker]
)
def test_tracker_results_do_not_depend_on_batching(
    tracker_class: type[BaseTracker], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Grouped predicts and updates give the same results as one call per track."""
    kwargs = {"enable_cmc": False} if tracker_class in (BoTSORTTracker, McByteTracker) else {}
    calls = {"predict": 0, "update": 0}
    for name in calls:
        original = getattr(KalmanFilter, f"{name}_batch")

        def count(
            *args: object, _name: str = name, _original: Callable[..., None] = original, **options: object
        ) -> None:
            calls[_name] += 1
            _original(*args, **options)

        monkeypatch.setattr(KalmanFilter, f"{name}_batch", staticmethod(count))

    batched = _track_moving_boxes(tracker_class(**kwargs))
    assert min(calls.values()) > 0
    calls.update(predict=0, update=0)
    monkeypatch.setattr(state_representations, "_MIN_PREDICT_BATCH", 1000)
    monkeypatch.setattr(state_representations, "_MIN_UPDATE_BATCH", 1000)
    individual = _track_moving_boxes(tracker_class(**kwargs))

    assert calls == {"predict": 0, "update": 0}
    assert len(batched) == len(individual)
    for left, right in zip(batched, individual):
        np.testing.assert_array_equal(left, right)


def test_tracklet_batch_preserves_predict_override() -> None:
    """A tracklet subclass that overrides `predict` keeps its own behavior."""
    calls: list[int] = []

    class CustomTracklet(SORTTracklet):
        def predict(self, timing: PredictTiming = FIXED_RATE_TIMING) -> np.ndarray:
            calls.append(1)
            return super().predict(timing)

    tracklets = [CustomTracklet(np.array([10.0, 20.0, 40.0, 80.0])) for _ in range(12)]
    CustomTracklet.predict_batch(tracklets, FIXED_RATE_TIMING)

    assert len(calls) == 12


def test_ocsort_batch_preserves_update_override() -> None:
    """An OC-SORT tracklet subclass that overrides `update` keeps its own behavior."""
    calls: list[int] = []

    class CustomTracklet(OCSORTTracklet):
        def update(self, bbox: np.ndarray, timing: PredictTiming = FIXED_RATE_TIMING) -> None:
            calls.append(1)
            super().update(bbox, timing)

    box = np.array([10.0, 20.0, 40.0, 80.0])
    tracklets = [CustomTracklet(box) for _ in range(3)]
    OCSORTTracklet.update_batch(tracklets, [box + 1] * 3, FIXED_RATE_TIMING)

    assert len(calls) == 3


def test_estimator_batch_preserves_predict_override() -> None:
    """An estimator subclass that overrides `predict` keeps its own behavior."""
    calls: list[int] = []

    class CustomEstimator(XYXYStateEstimator):
        def predict(self, frame_step: float = 1.0, frame_rate: float | None = None) -> None:
            calls.append(1)
            super().predict(frame_step, frame_rate)

    estimators = [CustomEstimator(np.array([10.0, 20.0, 40.0, 80.0])) for _ in range(12)]
    batched = XYXYStateEstimator._try_predict_batch(estimators)

    assert not batched
    assert not calls


def test_estimator_batch_preserves_filter_predict_override() -> None:
    """A filter subclass that overrides `predict` keeps its own behavior."""
    calls: list[int] = []

    class CountingFilter(KalmanFilter):
        def predict(self) -> None:
            calls.append(1)
            super().predict()

    estimators = [XYXYStateEstimator(np.array([10.0, 20.0, 40.0, 80.0])) for _ in range(12)]
    for estimator in estimators:
        estimator.kf.__class__ = CountingFilter
    batched = XYXYStateEstimator._try_predict_batch(estimators)

    assert not batched
    assert not calls


def test_botsort_batch_refreshes_measurement_noise() -> None:
    """Batched BoT-SORT updates use noise sized to the current box, as `update` does."""
    tracklets = [BoTSORTTracklet(np.array([10.0, 20.0, 40.0, 80.0]) * (i + 1)) for i in range(3)]
    for tracklet in tracklets:
        tracklet.state_estimator.kf.state[2:4] *= 1.5
    expected = copy.deepcopy(tracklets)
    boxes = [np.array([12.0, 22.0, 60.0, 110.0]) * (i + 1) for i in range(3)]

    for tracklet, box in zip(expected, boxes):
        tracklet.update(box)
    BoTSORTTracklet.update_batch(tracklets, boxes)

    for batched, single in zip(tracklets, expected):
        np.testing.assert_array_equal(batched.state_estimator.kf.state, single.state_estimator.kf.state)
        np.testing.assert_array_equal(
            batched.state_estimator.kf.measurement_noise, single.state_estimator.kf.measurement_noise
        )


def _tracklets(tracklet_class: Callable[[np.ndarray], BaseTracklet], count: int = 12) -> list[Any]:
    """Return separate tracklets with different boxes."""
    return [tracklet_class(np.array([10.0, 20.0, 40.0, 80.0]) + 5 * i) for i in range(count)]


TRACKLET_CLASSES = [SORTTracklet, ByteTrackTracklet, OCSORTTracklet, BoTSORTTracklet, McByteTracklet]


@pytest.mark.parametrize("method", ["predict", "update"])
@pytest.mark.parametrize("owner", ["tracklet", "estimator", "filter"])
@pytest.mark.parametrize("tracklet_class", TRACKLET_CLASSES)
def test_batch_preserves_methods_replaced_on_one_object(
    tracklet_class: Any, owner: str, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A method replaced on a single object is still called."""
    tracklets = _tracklets(tracklet_class)
    estimator = tracklets[4].state_estimator
    target = {"tracklet": tracklets[4], "estimator": estimator, "filter": estimator.kf}[owner]
    original = getattr(target, method)
    calls: list[int] = []

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(target, method, counting)
    if method == "predict":
        tracklet_class.predict_batch(tracklets, FIXED_RATE_TIMING)
    else:
        tracklet_class.update_batch(tracklets, [np.array([12.0, 22.0, 42.0, 82.0])] * 12)

    assert calls == [1]


@pytest.mark.parametrize("tracklet_class", TRACKLET_CLASSES)
def test_batch_gives_each_filter_its_own_arrays(tracklet_class: Any) -> None:
    """A kept tracklet does not keep the arrays of the whole batch alive."""
    tracklets = _tracklets(tracklet_class)

    for _ in range(2):
        tracklet_class.predict_batch(tracklets, FIXED_RATE_TIMING)
        tracklet_class.update_batch(tracklets, [np.array([12.0, 22.0, 42.0, 82.0])] * 12)

    kf = tracklets[0].state_estimator.kf
    for name in ("state", "state_covariance", "state_prior", "state_covariance_prior", "kalman_gain", "innovation"):
        assert getattr(kf, name).base is None, name


@pytest.mark.parametrize("tracklet_class", TRACKLET_CLASSES)
def test_failed_batch_updates_the_tracklets_before_the_failure(tracklet_class: Any) -> None:
    """A singular filter raises, with the tracklets before it updated and the others not."""
    tracklets = _tracklets(tracklet_class, count=5)
    for tracklet in tracklets:
        tracklet.predict()
    kf = tracklets[2].state_estimator.kf
    kf.state_covariance = np.zeros_like(kf.state_covariance)
    tracklets[2].state_estimator.set_kf_covariances(measurement_noise=np.zeros_like(kf.measurement_noise))
    tracklets[2]._refresh_measurement_noise_from_state = lambda: None
    tracklets[2]._prepare_update = lambda: None
    before = [tracklet.state_estimator.kf.state.copy() for tracklet in tracklets]

    with pytest.raises(np.linalg.LinAlgError):
        tracklet_class.update_batch(tracklets, [np.array([13.0, 25.0, 47.0, 88.0])] * 5)

    changed = [not np.array_equal(t.state_estimator.kf.state, old) for t, old in zip(tracklets, before)]
    assert changed == [True, True, False, False, False]
    assert [tracklet.time_since_update for tracklet in tracklets] == [0, 0, 1, 1, 1]


def test_batch_handles_repeated_tracklets_one_by_one() -> None:
    """A tracklet listed more than once is predicted and updated each time, in order."""
    tracklet, expected = _tracklets(OCSORTTracklet, count=1)[0], _tracklets(OCSORTTracklet, count=1)[0]
    boxes = [np.array([12.0, 22.0, 42.0, 82.0]) + 3 * i for i in range(12)]

    OCSORTTracklet.predict_batch([tracklet] * 12, FIXED_RATE_TIMING)
    OCSORTTracklet.update_batch([tracklet] * 12, boxes)
    for _ in boxes:
        expected.predict()
    for box in boxes:
        expected.update(box)

    np.testing.assert_array_equal(tracklet.state_estimator.kf.state, expected.state_estimator.kf.state)
    np.testing.assert_array_equal(tracklet.velocity, expected.velocity)


@pytest.mark.parametrize("change", ["dtype", "shared-filter", "type"])
def test_estimators_that_differ_are_not_batched(change: str) -> None:
    """Estimators with other dtypes or types, or with one filter, keep the individual path."""

    class OtherEstimator(XYXYStateEstimator):
        pass

    estimators = [XYXYStateEstimator(np.array([10.0, 20.0, 40.0, 80.0]) + i) for i in range(12)]
    if change == "dtype":
        estimators[3].kf.state = estimators[3].kf.state.astype(np.float32)
    elif change == "shared-filter":
        estimators[3].kf = estimators[2].kf
    else:
        estimators[3] = OtherEstimator(np.array([10.0, 20.0, 40.0, 80.0]))
    boxes = [np.array([12.0, 22.0, 42.0, 82.0])] * 12

    assert not XYXYStateEstimator._try_predict_batch(estimators)
    assert not XYXYStateEstimator._try_update_batch(estimators, boxes)


def test_botsort_assignment_can_be_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    """A replaced `_assign_track_detection` decides which box reaches the track."""
    corners = np.arange(12)[:, None] * 100.0 + np.array([[20.0, 30.0]])
    detections = sv.Detections(xyxy=np.hstack([corners, corners + 60.0]), confidence=np.full(12, 0.9))
    shifted, plain = BoTSORTTracker(enable_cmc=False), BoTSORTTracker(enable_cmc=False)
    assign = shifted._assign_track_detection

    def assign_shifted(track: BoTSORTTracklet, bbox: np.ndarray, *args: Any) -> None:
        assign(track, bbox + 25, *args)

    monkeypatch.setattr(shifted, "_assign_track_detection", assign_shifted)
    for tracker in (shifted, plain):
        tracker.update(detections)
        tracker.update(detections)

    for moved, still in zip(shifted.tracks, plain.tracks):
        assert moved.number_of_successful_updates == still.number_of_successful_updates
        assert moved.get_state_bbox()[0] > still.get_state_bbox()[0] + 5


def _grid(count: int, x: float, size: float = 60.0) -> np.ndarray:
    """Return `count` separate square boxes in a column at `x`."""
    corners = np.column_stack([np.full(count, x), np.arange(count) * 150.0 + 20.0])
    return np.hstack([corners, corners + size])


@pytest.mark.parametrize("tracker_class", [BoTSORTTracker, CBIoUTracker, McByteTracker])
def test_unconfirmed_tracks_get_their_own_boxes(tracker_class: Any) -> None:
    """New tracks, matched after the confirmed ones, are updated with their own detections."""
    tracker = tracker_class() if tracker_class is CBIoUTracker else tracker_class(enable_cmc=False)
    confirmed, new = _grid(4, 20.0), _grid(4, 800.0)
    everything = np.vstack([confirmed, new])
    for boxes in (confirmed, everything, everything):
        tracker.update(sv.Detections(xyxy=boxes, confidence=np.full(len(boxes), 0.9)))

    states = np.array([track.get_state_bbox() for track in tracker.tracks])
    np.testing.assert_allclose(states, everything, atol=1.0)


def test_ocsort_second_matching_updates_each_track_with_its_own_box() -> None:
    """Objects that stop suddenly are matched by their last box and updated with the right one."""
    tracker = OCSORTTracker(minimum_iou_threshold=0.6)
    steady, moving = _grid(4, 20.0), _grid(4, 600.0)
    for step in (0.0, 5.0, 10.0, 15.0, 20.0, 20.0, 20.0, 0.0):
        moving = moving + np.array([step, 0.0, step, 0.0])
        boxes = np.vstack([steady, moving])
        tracker.update(sv.Detections(xyxy=boxes, confidence=np.full(8, 0.9)))

    np.testing.assert_array_equal([track.last_observation for track in tracker.tracks], boxes)


def test_tracker_uses_the_boxes_of_a_replaced_predict(monkeypatch: pytest.MonkeyPatch) -> None:
    """The boxes used for matching come from a replaced `predict`."""
    tracker = OCSORTTracker()
    tracker.update(sv.Detections(xyxy=_grid(12, 20.0), confidence=np.full(12, 0.9)))
    expected = np.array([1.0, 2.0, 3.0, 4.0])
    monkeypatch.setattr(tracker.tracks[5], "predict", lambda timing: expected)

    predictions = tracker._predict_tracklets(tracker.tracks, FIXED_RATE_TIMING, return_predictions=True)

    assert predictions[tracker.tracks[5]] is expected
