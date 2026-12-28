from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import app as web  # noqa: E402
from PIL import Image  # noqa: E402
from model2 import scene_graph  # noqa: E402


class PanoramaPageTests(unittest.TestCase):
    def _get(self, layout_path=None) -> str:
        client = web.app.test_client()
        if layout_path:
            with client.session_transaction() as session:
                session["uploaded_file"] = "room.jpg"
        with patch.object(web, "resolve_final_layout_path", return_value=(layout_path, "original")):
            response = client.get("/panorama")
        self.assertEqual(response.status_code, 200)
        return response.get_data(as_text=True)

    @staticmethod
    def _data(html: str) -> dict:
        return json.loads(html.split('id="panorama360Data">')[1].split("</script>")[0])

    def test_without_layout_uses_the_sample(self) -> None:
        html = self._get()
        self.assertNotIn('id="panorama360Scene"', html)
        self.assertIn("sample_scene.json", html)
        self.assertEqual(len(self._data(html)["occluders"]), 2)

    def test_saved_layout_is_embedded(self) -> None:
        layout = scene_graph.from_analysis({"room": {"aspect_ratio_width_to_depth": 1.0}, "objects": [
            {"id": "desk_1", "category": "desk", "label_ko": "책상", "x": 0.5, "y": 0.5,
             "width": 0.3, "depth": 0.2, "height_m": 0.7, "confidence": 0.9}]}, width_m=3.0, depth_m=4.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "layout.json"
            path.write_text(json.dumps(layout), encoding="utf-8")
            html = self._get(str(path))
        self.assertIn('id="panorama360Scene"', html)
        self.assertIn("desk_1", html)

    def test_broken_layout_falls_back_to_the_sample(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "layout.json"
            path.write_text("{", encoding="utf-8")
            self.assertNotIn('id="panorama360Scene"', self._get(str(path)))


class PanoramaUploadTests(unittest.TestCase):
    CORNERS = [[0.1, 0.7], [0.4, 0.7], [0.6, 0.7], [0.9, 0.7]]

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patcher = patch.object(web, "UPLOAD_DIR", folder.name)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = web.app.test_client()

    def _upload(self, size=(400, 200), height="1.5", name="room.jpg", raw=None):
        buffer = io.BytesIO(raw or b"")
        if raw is None:
            exif = Image.Exif()
            exif[0x010F] = "camera"
            Image.new("RGB", size, "white").save(buffer, "JPEG", exif=exif)
            buffer.seek(0)
        return self.client.post("/panorama", data={"photo": (buffer, name), "camera_height": height})

    def _page_data(self) -> dict:
        html = self.client.get("/panorama").get_data(as_text=True)
        return json.loads(html.split('id="panorama360Data">')[1].split("</script>")[0])

    def test_photo_then_corners(self) -> None:
        self.assertEqual(self._upload().status_code, 302)
        (saved,) = self.folder.iterdir()
        with Image.open(saved) as photo:
            self.assertEqual(photo.size, (400, 200))
            self.assertFalse(photo.getexif())
        page = self._page_data()
        self.assertTrue(page["image"].endswith(saved.name))
        self.assertEqual((page["hdr"], page["corners"], page["camera_height"]), (None, None, 1.5))

        response = self.client.post("/panorama", data={"corners": json.dumps(self.CORNERS)})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self._page_data()["corners"], self.CORNERS)

    def test_unusable_uploads_are_rejected_and_not_saved(self) -> None:
        for case in ({"size": (400, 300)}, {"raw": b"not an image"}, {"height": "nan"}, {"height": "9"}):
            with self.subTest(case):
                self.assertEqual(self._upload(**case).status_code, 400)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_oversized_body_is_rejected(self) -> None:
        with patch.object(web, "PANORAMA_MAX_BYTES", 500):
            self.assertEqual(self._upload().status_code, 400)
            big = self.client.post("/panorama", data={"corners": "x" * 1000})
        self.assertEqual(big.status_code, 400)
        self.assertIn("60MB", big.get_data(as_text=True))
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_new_photo_replaces_the_previous_file(self) -> None:
        self._upload()
        (first,) = self.folder.iterdir()
        self._upload(size=(200, 200))  # 쓸 수 없는 사진이면 이전 것을 지킨다
        self.assertTrue(first.exists())
        self._upload()
        (second,) = self.folder.iterdir()
        self.assertNotEqual(first.name, second.name)

    def test_bad_corners_are_rejected(self) -> None:
        self.assertEqual(self.client.post("/panorama", data={"corners": json.dumps(self.CORNERS)}).status_code, 400)
        self._upload()
        for bad in ("", "{}", "[1,2,3,4]", json.dumps(self.CORNERS[:3]), "[[0,0.2],[0,0.7],[0,0.7],[0,0.7]]"):
            with self.subTest(bad):
                self.assertEqual(self.client.post("/panorama", data={"corners": bad}).status_code, 400)
        self.assertIsNone(self._page_data()["corners"])

    def test_missing_file_falls_back_to_the_default_room(self) -> None:
        self._upload()
        next(self.folder.iterdir()).unlink()
        self.assertIn("small_empty_room_1", self._page_data()["image"])


if __name__ == "__main__":
    unittest.main()
