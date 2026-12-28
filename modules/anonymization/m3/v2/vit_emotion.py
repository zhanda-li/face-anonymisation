"""FER2013-trained public ViT ONNX evaluator with recorded preprocessing."""

import pathlib, json, numpy as np, cv2
from PIL import Image
from swap_core import session, ROOT


class ViTEmotion:
    """固定七类 ViT 分类器，按模型配置重现归一化和标签映射。"""
    names = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

    def __init__(self, root=ROOT, grayscale=True):
        self.root = pathlib.Path(root)
        self.net = session(self.root / "models/vit_fer2013.onnx", 4)
        self.grayscale = grayscale
        self.config = json.loads(
            (self.root / "models/vit_preprocessor_config.json").read_text(encoding="utf-8")
        )
        labels = json.loads((self.root / "models/vit_config.json").read_text(encoding="utf-8"))[
            "id2label"
        ]
        assert [labels[str(i)] for i in range(7)] == self.names
        self.mean = np.array(self.config.get("image_mean", [0.5] * 3), np.float32).reshape(1, 1, 3)
        self.std = np.array(self.config.get("image_std", [0.5] * 3), np.float32).reshape(1, 1, 3)

    def predict(self, img, face=None):
        """可选人脸裁剪、灰度转三通道、尺寸归一化及概率计算。"""
        if face is not None:
            x, y, w, h = face[:4]
            x0 = max(0, int(x))
            y0 = max(0, int(y))
            x1 = min(img.shape[1], int(x + w))
            y1 = min(img.shape[0], int(y + h))
            if x1 > x0 and y1 > y0:
                img = img[y0:y1, x0:x1]
        if self.grayscale:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            rgb = np.repeat(gray[:, :, None], 3, axis=2)
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        size = self.config.get("size", 224)
        width = size.get("width", 224) if isinstance(size, dict) else size
        height = size.get("height", 224) if isinstance(size, dict) else size
        pil = Image.fromarray(rgb).resize((width, height), resample=self.config.get("resample", 2))
        x = (np.asarray(pil).astype(np.float32) / 255 - self.mean) / self.std
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        scores = self.net.run(None, {self.net.get_inputs()[0].name: x})[0].flatten()
        p = np.exp(scores - scores.max())
        p /= p.sum()
        return int(p.argmax()), p
