"""Native video API regression tests without weights or a GPU."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from contextlib import closing

import numpy as np
from PIL import Image

from sam3.video import SAM3Video, VideoResults


def output(index, empty=False):
    ids = [] if empty else [7]
    return {
        "frame_index": index,
        "outputs": {
            "out_obj_ids": np.array(ids, dtype=np.int64),
            "out_probs": np.full(len(ids), 0.9),
            "out_boxes_xywh": np.tile([0.25, 0.25, 0.5, 0.5], (len(ids), 1)),
            "out_binary_masks": np.ones((len(ids), 8, 12), dtype=bool),
        },
    }


class TestNativeVideo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.source = Path(self.tmp.name) / "input.mp4"
        self.source.touch()
        self.predictor = Mock()
        self.predictor.handle_request.return_value = {"session_id": "session"}
        self.predictor.handle_stream_request.side_effect = (
            lambda _: (r for r in [output(0), output(1), output(2, empty=True)])
        )
        with patch("sam3.video._build_predictor", return_value=self.predictor):
            self.model = SAM3Video()

    def test_persistent_prompt_and_native_ids(self):
        results = list(self.model.track(self.source, " person "))
        self.assertEqual([r.frame_index for r in results], [0, 1, 2])
        self.assertEqual(results[0].track_ids.tolist(), [7])
        self.assertEqual(results[1].track_ids.tolist(), [7])
        self.assertEqual(results[0].prompt, "person")
        np.testing.assert_allclose(results[0].boxes, [[3, 2, 9, 6]])
        self.assertEqual(results[2].boxes.shape, (0, 4))
        self.assertEqual(results[2].masks.shape, (0, 8, 12))
        requests = [c.args[0] for c in self.predictor.handle_request.call_args_list]
        self.assertEqual([r["type"] for r in requests],
                         ["start_session", "add_prompt", "close_session"])
        self.assertEqual(requests[1]["text"], "person")
        self.assertEqual(requests[1]["frame_index"], 0)
        self.predictor.handle_stream_request.assert_called_once_with({
            "type": "propagate_in_video", "session_id": "session",
            "propagation_direction": "forward", "start_frame_index": 0,
        })

    def test_close_early_and_reuse(self):
        with closing(self.model.track(self.source, "person")) as results:
            next(results)
            with self.assertRaises(RuntimeError):
                next(self.model.track(self.source, "dog"))
        self.assertEqual(self.predictor.handle_request.call_args.args[0]["type"],
                         "close_session")
        self.assertEqual(len(list(self.model.track(self.source, "dog"))), 3)

    def test_failed_prompt_closes_session(self):
        def request(req):
            if req["type"] == "add_prompt":
                raise RuntimeError("prompt failed")
            return {"session_id": "session"}
        self.predictor.handle_request.side_effect = request
        with self.assertRaisesRegex(RuntimeError, "prompt failed"):
            list(self.model.track(self.source, "person"))
        self.assertEqual(self.predictor.handle_request.call_args.args[0]["type"],
                         "close_session")
        self.assertFalse(self.model._active)

    def test_bad_prompt_and_missing_file(self):
        for prompt in ("", [], ["person", "dog"], "visual"):
            with self.assertRaises(ValueError):
                list(self.model.track(self.source, prompt))
        with self.assertRaises(FileNotFoundError):
            list(self.model.track(self.source.with_name("missing.mp4"), "person"))
        self.predictor.handle_request.assert_not_called()

    def test_plot_preserves_source(self):
        result = VideoResults._from_output(0, "person", output(0)["outputs"])
        image = Image.new("RGB", (12, 8))
        annotated = result.plot(image)
        self.assertEqual(annotated.size, image.size)
        self.assertNotEqual(annotated.tobytes(), image.tobytes())
        self.assertEqual(image.tobytes(), bytes(12 * 8 * 3))
        with self.assertRaises(ValueError):
            result.plot(Image.new("RGB", (1, 1)))

    def test_export_uses_all_frames_and_releases_resources(self):
        cv2 = Mock()
        cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT = 1, 2, 3
        cap = cv2.VideoCapture.return_value
        cap.isOpened.return_value = True
        cap.get.side_effect = {1: 25, 2: 12, 3: 8}.get
        frame = np.zeros((8, 12, 3), dtype=np.uint8)
        cap.read.side_effect = [(True, frame)] * 3 + [(False, None)]
        cv2.cvtColor.side_effect = lambda pixels, code: pixels[..., ::-1].copy()
        writer = cv2.VideoWriter.return_value
        writer.isOpened.return_value = True
        dest = self.source.with_name("output.mp4")
        with patch.dict(sys.modules, {"cv2": cv2}):
            self.assertEqual(self.model.save_video(self.source, "person", dest), dest)
        self.assertEqual(writer.write.call_count, 3)
        cap.release.assert_called_once()
        writer.release.assert_called_once()
        self.assertEqual(self.predictor.handle_request.call_args.args[0]["type"],
                         "close_session")
