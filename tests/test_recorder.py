import numpy as np

from src.capture.recorder import TIMESTAMPS_FILE, FrameRecorder


def test_frames_are_written_in_order_with_timestamps(tmp_path) -> None:
    recorder = FrameRecorder(tmp_path, interval_seconds=0.2)
    frame = np.zeros((40, 30, 3), np.uint8)
    saved = [recorder.maybe_save(frame, t) for t in (0.0, 0.1, 0.25, 0.5)]
    recorder.close()
    assert [s is not None for s in saved] == [True, False, True, True]
    log = (recorder.directory / TIMESTAMPS_FILE).read_text().splitlines()
    assert log == ["frame_00001.png,0.000", "frame_00002.png,0.250", "frame_00003.png,0.500"]
    assert all((recorder.directory / line.split(",")[0]).is_file() for line in log)
