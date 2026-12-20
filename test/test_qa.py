import pytest

from lhotse import (
    Features,
    FeatureSet,
    RecordingSet,
    SupervisionSegment,
    SupervisionSet,
    fix_manifests,
    validate,
    validate_recordings_and_supervisions,
)
from lhotse.qa import remove_missing_recordings_and_supervisions, validate_features
from lhotse.testing.dummies import DummyManifest, as_lazy, dummy_recording


def test_validate_features_consistent_num_frames_does_not_raise():
    manifest = Features(
        type="irrelevant",
        num_frames=100,
        num_features=40,
        frame_shift=0.01,
        sampling_rate=16000,
        start=0.0,
        duration=1.0,
        storage_type="irrelevant",
        storage_path="irrelevant",
        storage_key="irrelevant",
    )
    validate_features(manifest)


def test_validate_features_inconsistent_num_frames_raises():
    manifest = Features(
        type="irrelevant",
        num_frames=101,
        num_features=40,
        frame_shift=0.01,
        sampling_rate=16000,
        start=0.0,
        duration=1.0,
        storage_type="irrelevant",
        storage_path="irrelevant",
        storage_key="irrelevant",
    )
    with pytest.raises(AssertionError):
        validate_features(manifest)


def test_remove_missing_recordings_and_supervisions():
    recordings = DummyManifest(RecordingSet, begin_id=0, end_id=100)
    supervisions = DummyManifest(SupervisionSet, begin_id=50, end_id=150)
    fix_recs, fix_sups = remove_missing_recordings_and_supervisions(
        recordings, supervisions
    )
    expected_ids = [f"dummy-recording-{idx:04d}" for idx in range(50, 100)]
    assert [r.id for r in fix_recs] == expected_ids
    assert [s.recording_id for s in fix_sups] == expected_ids


def test_remove_missing_recordings_and_supervisions_lazy():
    with (
        as_lazy(DummyManifest(RecordingSet, begin_id=0, end_id=100)) as recordings,
        as_lazy(DummyManifest(SupervisionSet, begin_id=50, end_id=150)) as supervisions,
    ):
        fix_recs, fix_sups = remove_missing_recordings_and_supervisions(
            recordings, supervisions
        )
        expected_ids = [f"dummy-recording-{idx:04d}" for idx in range(50, 100)]
        assert [r.id for r in fix_recs] == expected_ids
        assert [s.recording_id for s in fix_sups] == expected_ids


def test_validate_feature_set_runs():
    features = DummyManifest(FeatureSet, begin_id=0, end_id=100)
    validate(features)


def test_validate_empty_supervision_set_does_not_raise():
    validate(SupervisionSet.from_segments([]))


def test_fix_manifests_discards_supervision_starting_at_recording_end():
    recording = dummy_recording(0, duration=1.0)
    spans = [
        ("inside", 0.25, 0.25),
        ("ends-at-boundary", 0.5, 0.5),
        ("straddles-boundary", 0.75, 0.5),
        ("starts-at-boundary", 1.0, 0.25),
        ("starts-after-boundary", 1.25, 0.25),
    ]
    supervisions = SupervisionSet.from_segments(
        SupervisionSegment(
            id=name, recording_id=recording.id, start=start, duration=dur
        )
        for name, start, dur in spans
    )
    recs, sups = fix_manifests(RecordingSet.from_recordings([recording]), supervisions)

    validate_recordings_and_supervisions(recs, sups)
    assert [(s.id, s.start, s.duration) for s in sups] == [
        ("inside", 0.25, 0.25),
        ("ends-at-boundary", 0.5, 0.5),
        ("straddles-boundary", 0.75, 0.25),
    ]
