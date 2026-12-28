"""YuNet detection plus the existing SFace and RAF evaluators."""

import pathlib
import sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party"))
from expression_reference import FacialExpressionRecog


class YuNet:
    """Use OpenCV's YuNet API, with a decoder for older OpenCV releases."""

    def __init__(self, weights, threshold):
        self.weights = str(weights)
        self.detector = cv2.FaceDetectorYN.create(
            self.weights, "", (256, 256), threshold, 0.3, 5000
        )
        version = tuple(int(part) for part in cv2.__version__.split(".")[:2])
        self.net = cv2.dnn.readNet(self.weights) if version < (4, 8) else None
        self.threshold = threshold

    def setScoreThreshold(self, threshold):
        self.detector.setScoreThreshold(threshold)
        self.threshold = threshold

    def detect(self, image):
        height, width = image.shape[:2]
        if self.net is None:
            self.detector.setInputSize((width, height))
            try:
                return self.detector.detect(image)[1]
            except cv2.error as error:
                if error.code != -204 or "getLayerData" not in str(error):
                    raise
                self.net = cv2.dnn.readNet(self.weights)
        padded = cv2.copyMakeBorder(image, 0, -height % 32, 0, -width % 32, cv2.BORDER_CONSTANT)
        self.net.setInput(cv2.dnn.blobFromImage(padded))
        names = [
            f"{head}_{stride}" for head in ("cls", "obj", "bbox", "kps") for stride in (8, 16, 32)
        ]
        outputs = self.net.forward(names)
        rows = []
        for index, stride in enumerate((8, 16, 32)):
            cls, obj, box, landmarks = (outputs[i][0] for i in range(index, 12, 3))
            scores = np.sqrt(np.clip(cls[:, 0], 0, 1) * np.clip(obj[:, 0], 0, 1))
            keep = np.flatnonzero(scores >= self.threshold)
            cols = padded.shape[1] // stride
            grid = np.column_stack((keep % cols, keep // cols))
            size = np.exp(box[keep, 2:]) * stride
            xy = (grid + box[keep, :2]) * stride - size / 2
            points = (landmarks[keep].reshape(-1, 5, 2) + grid[:, None, :]) * stride
            rows.extend(np.column_stack((xy, size, points.reshape(-1, 10), scores[keep])))
        if not rows:
            return None
        faces = np.asarray(rows, dtype=np.float32)
        indices = cv2.dnn.NMSBoxes(
            faces[:, :4].astype(int).tolist(),
            faces[:, -1].tolist(),
            self.threshold,
            0.3,
            top_k=5000,
        )
        return faces[np.asarray(indices, dtype=int).reshape(-1)]


class Evaluator:
    """独立 YuNet 检测、SFace 身份特征和 RAF 七类表情评价。"""
    def __init__(self, root=ROOT, threshold=0.7):
        self.det = YuNet(root / "models/yunet.onnx", threshold)
        self.rec = cv2.FaceRecognizerSF.create(str(root / "models/sface.onnx"), "")
        self.fer = FacialExpressionRecog(str(root / "models/expression.onnx"))

    def face(self, img):
        faces = self.det.detect(img)
        return max(faces, key=lambda f: f[2] * f[3]) if faces is not None and len(faces) else None

    def identity(self, img, face):
        """返回对齐人脸的归一化 SFace 向量。"""
        aligned = self.rec.alignCrop(img, face)
        embedding = self.rec.feature(aligned).flatten()
        return embedding / (np.linalg.norm(embedding) + 1e-9)

    def expression(self, img, face):
        """返回 RAF 表情预测的整数类别。"""
        return int(self.fer.infer(img, face[:-1])[0])

    def expression_probabilities(self, img, face):
        # Reuse the OpenCV Zoo model and preprocessing used by expression().
        blob = self.fer._preprocess(img, face[:-1])
        self.fer._model.setInput(blob, self.fer._inputNames)
        logits = self.fer._model.forward(self.fer._outputNames)[0].flatten()
        probs = np.exp(logits - logits.max())
        return probs / probs.sum()

    def evaluate(self, img):
        face = self.face(img)
        if face is None:
            return None
        return self.identity(img, face), self.expression(img, face)


def save(path, img):
    """以无损 PNG 保存生成图像，支持含中文的文件路径。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("encode_failed")
    encoded.tofile(str(path))
