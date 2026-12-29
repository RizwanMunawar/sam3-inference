"""CLI tests with mocked inference; no model checkpoint needed."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from PIL import Image

import sam3
from sam3.cli import main


class TestCLI(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "input.png"
        Image.new("RGB", (8, 6)).save(self.source)
        self.weights = self.root / "sam3.pt"
        self.weights.touch()

    def invoke(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(list(map(str, args)))
        return code, stdout.getvalue(), stderr.getvalue()

    def test_predict_exports_and_options(self):
        constructor = Mock()
        result = MagicMock()
        result.__len__.return_value = 1
        result.image = Image.new("RGB", (8, 6))
        result.names = ("dog", "cat")
        result.labels = ["dog"]
        result.class_ids = np.array([0])
        result.boxes = np.array([[1., 2., 3., 4.]])
        result.scores = np.array([0.8])
        result.masks.numpy.return_value = np.ones((1, 6, 8), dtype=bool)
        constructor.return_value.predict.return_value = result
        output = self.root / "out" / "image.png"
        labels = self.root / "out" / "labels.txt"
        json_path = self.root / "out" / "detections.json"
        masks = self.root / "out" / "masks.npz"
        with patch.dict(sam3.__dict__, {"SAM3": constructor}):
            code, stdout, stderr = self.invoke(
                "predict", self.source, "--weights", self.weights,
                "-p", "dog", "-p", "cat", "--device", "cpu", "--conf", 0.3,
                "--output", output, "--yolo", labels, "--json", json_path,
                "--mask-output", masks, "--hide-conf",
            )
        self.assertEqual(code, 0, stderr)
        self.assertIn("1 detections", stdout)
        constructor.assert_called_once_with(
            self.weights, device="cpu", imgsz=1008, backbone_precision="fp32", compile=False,
            backbone_backend="pytorch",
        )
        constructor.return_value.predict.assert_called_once_with(
            self.source, ["dog", "cat"], conf=0.3, return_masks=True, prune_masks=False,
        )
        result.save.assert_called_once_with(
            output, alpha=0.35, show_boxes=True, show_masks=True, show_labels=True, show_conf=False,
        )
        result.save_yolo.assert_called_once_with(labels)
        self.assertEqual(json.loads(json_path.read_text())["boxes_xyxy"], [[1., 2., 3., 4.]])
        with np.load(masks) as archive:
            np.testing.assert_array_equal(archive["masks"], np.ones((1, 6, 8), dtype=bool))

    def test_detection_only(self):
        constructor = Mock()
        constructor.return_value.predict.return_value = MagicMock()
        with patch.dict(sam3.__dict__, {"SAM3": constructor}):
            code, _, stderr = self.invoke(
                "predict", self.source, "-p", "car", "--detect-only", "-o", self.root / "out.png",
            )
        self.assertEqual(code, 0, stderr)
        constructor.return_value.predict.assert_called_once_with(
            self.source, ["car"], conf=0.5, return_masks=False, prune_masks=False,
        )
        self.assertIsNone(constructor.call_args.args[0])

    def test_invalid_paths_and_modes_prevent_model_loading(self):
        constructor = Mock()
        with patch.dict(sam3.__dict__, {"SAM3": constructor}):
            for argv in (
                ("predict", self.source, "-p", "dog", "-o", self.source),
                ("predict", self.source, "-p", "dog", "--detect-only", "--mask-output", self.root / "m.npz"),
                ("predict", self.root / "missing.png", "-p", "dog"),
                ("predict", self.source, "-p", "dog", "--model", self.root / "missing.pt"),
                ("predict", self.source, "-p", "dog", "-p", " dog "),
            ):
                with self.subTest(argv=argv):
                    code, _, stderr = self.invoke(*argv)
                    self.assertEqual(code, 1)
                    self.assertIn("Error:", stderr)
            constructor.assert_not_called()

    def test_track(self):
        video = self.root / "input.mp4"
        video.touch()
        output = self.root / "tracked.mp4"
        constructor = Mock()
        with patch.dict(sam3.__dict__, {"SAM3Video": constructor}):
            code, stdout, stderr = self.invoke(
                "track", video, "-p", "person", "--model", self.weights, "-o", output,
            )
        self.assertEqual(code, 0, stderr)
        self.assertIn("Tracked video", stdout)
        constructor.assert_called_once_with(self.weights)
        constructor.return_value.save_video.assert_called_once_with(
            video, "person", filename=output,
            alpha=0.35, show_boxes=True, show_masks=True, show_labels=True, show_conf=True,
        )

    def test_help_and_version(self):
        for args, expected in ((["--help"], "predict"), (["--version"], "sam3-inference"),
                               (["predict", "--help"], "--detect-only"), (["track", "--help"], "--prompt")):
            with self.subTest(args=args), contextlib.redirect_stdout(io.StringIO()) as output:
                with self.assertRaises(SystemExit) as stopped:
                    main(args)
                self.assertEqual(stopped.exception.code, 0)
                self.assertIn(expected, output.getvalue())

    def test_invalid_numeric_argument(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as stopped:
                main(["predict", str(self.source), "-p", "dog", "--conf", "nan"])
        self.assertEqual(stopped.exception.code, 2)


def test_public_exports():
    from sam3.api import SAM3, Results, ImageSession
    from sam3.video import SAM3Video, VideoResults
    from sam3.model_builder import build_sam3_image_model

    assert sam3.SAM3 is SAM3
    assert sam3.Results is Results
    assert sam3.ImageSession is ImageSession
    assert sam3.SAM3Video is SAM3Video
    assert sam3.VideoResults is VideoResults
    assert sam3.build_sam3_image_model is build_sam3_image_model


def test_package_import_does_not_load_model_dependencies():
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-c",
         "import sys, sam3; assert 'torch' not in sys.modules; "
         "assert 'sam3.model_builder' not in sys.modules; "
         "assert 'SAM3' in dir(sam3)"],
        check=True,
    )


if __name__ == "__main__":
    unittest.main()
