"""CPU identity replacement, adapted from InsightFace's public INSwapper API.
Source: https://github.com/deepinsight/insightface (MIT code; research-only weights).
Identity mixing is a heuristic and does not provide a formal privacy guarantee.
"""

import os, pathlib, hashlib, json, sys

if os.environ.get("FACE_ORT_DIR"):
    sys.path.insert(0, os.environ["FACE_ORT_DIR"])
import numpy as np, cv2, onnxruntime as ort

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARC = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    np.float32,
)


def mapping_matrix(path):
    """读取 InSwapper 身份映射矩阵，优先复用配套的 NPY 文件。"""
    cache = path.with_suffix(".emap.npy")
    if cache.exists():
        return np.load(cache)
    import onnx

    def varint(f):
        value = 0
        shift = 0
        while True:
            b = f.read(1)
            if not b:
                raise EOFError("Invalid protobuf")
            n = b[0]
            value |= (n & 127) << shift
            if n < 128:
                return value
            shift += 7

    def skip(f, wire):
        if wire == 0:
            varint(f)
        elif wire == 1:
            f.seek(8, 1)
        elif wire == 2:
            f.seek(varint(f), 1)
        elif wire == 5:
            f.seek(4, 1)
        else:
            raise ValueError("Unsupported protobuf wire type")

    with path.open("rb") as f:
        end = path.stat().st_size
        last = None
        while f.tell() < end:
            tag = varint(f)
            if tag >> 3 == 7:
                length = varint(f)
                graph_end = f.tell() + length
                while f.tell() < graph_end:
                    t = varint(f)
                    if t >> 3 == 5 and t & 7 == 2:
                        size = varint(f)
                        last = (f.tell(), size)
                        f.seek(size, 1)
                    else:
                        skip(f, t & 7)
                break
            else:
                skip(f, tag & 7)
        if last is None:
            raise ValueError("Missing initializer")
        f.seek(last[0])
        tensor = onnx.TensorProto()
        tensor.ParseFromString(f.read(last[1]))
        matrix = onnx.numpy_helper.to_array(tensor).copy()
    assert matrix.shape == (512, 512)
    np.save(cache, matrix)
    return matrix


def align(img, points, size):
    """由五点关键点估计相似变换，将人脸对齐至模型输入尺寸。"""
    dst = ARC.copy()
    if size % 112 == 0:
        dst *= size / 112
    else:
        dst *= size / 128
        dst[:, 0] += 8 * size / 128
    src = np.asarray(points, np.float64)
    target = dst.astype(np.float64)
    mu = src.mean(0)
    nu = target.mean(0)
    x = src - mu
    y = target - nu
    u, s, vt = np.linalg.svd(y.T @ x / len(src))
    sign = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1] = -1
    rotation = (u * sign) @ vt
    scale = (s * sign).sum() / (np.square(x).sum() / len(src))
    m = np.column_stack([scale * rotation, nu - scale * rotation @ mu]).astype(np.float32)
    return cv2.warpAffine(img, m, (size, size), borderValue=0), m


def session(path, threads=4):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if os.environ.get("FACE_USE_DML") == "1" and "inswapper" in str(path):
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DirectML provider requested but unavailable")
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = [
            ("DmlExecutionProvider", {"device_id": int(os.environ.get("FACE_DML_DEVICE", "0"))}),
            "CPUExecutionProvider",
        ]
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers)


class IdentitySwapper:
    """ArcFace 身份编码和 InSwapper 人脸替换。"""
    def __init__(self, root=ROOT, threads=4):
        self.root = pathlib.Path(root)
        self.arc = session(self.root / "models/arcface_w600k_r50.onnx", threads)
        self.net = session(self.root / "models/inswapper_128.onnx", threads)
        self.emap = mapping_matrix(self.root / "models/inswapper_128.onnx")
        self.inputs = [i.name for i in self.net.get_inputs()]

    def embedding(self, img, face):
        """对齐并提取单位长度身份嵌入，用于混合与余弦约束。"""
        crop, _ = align(img, face[4:14].reshape(5, 2), 112)
        blob = cv2.dnn.blobFromImage(
            crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        e = self.arc.run(None, {self.arc.get_inputs()[0].name: blob})[0].flatten()
        return e / (np.linalg.norm(e) + 1e-12)

    def pseudonym(self, source, bank, key, k=4, repel=0.0, beta=0.0):
        """根据固定种子从低相似度身份中采样、混合与归一化。"""
        # 先从身份库筛选与源身份余弦相似度较低的候选。
        similarities = np.asarray(bank) @ source
        eligible = np.flatnonzero(similarities < 0.2)
        if len(eligible) < k:
            raise ValueError("Insufficient identity-distant candidates")
        seed = int.from_bytes(hashlib.sha256(str(key).encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        best = None
        for trial in range(32):
            selected = rng.choice(eligible, k, replace=False)
            logits = -beta * similarities[selected]
            weights = np.exp(logits - logits.max())
            weights /= weights.sum()
            mixed = np.mean(bank[selected], axis=0) if beta == 0 else weights @ bank[selected]
            norm = np.linalg.norm(mixed)
            if norm <= 1e-8:
                continue
            mixed /= norm + 1e-12
            distance = float(mixed @ source)
            if best is None or distance < best[0]:
                best = (distance, mixed, selected)
            if distance < 0.15:
                break
        if best is None:
            raise ValueError("Degenerate identity mixtures")
        mixed = best[1]
        if repel:
            tangent = mixed - float(mixed @ source) * source
            tangent /= np.linalg.norm(tangent) + 1e-12
            mixed = np.sqrt(1 - repel * repel) * tangent - repel * source
        scores = -beta * similarities[best[2]]
        weights = np.exp(scores - scores.max())
        weights /= weights.sum()
        return mixed, {
            "candidate_indices": best[2].tolist(),
            "source_arcface_cosine": float(mixed @ source),
            "mix_count": k,
            "identity_repulsion": repel,
            "beta": beta,
            "candidate_weights": weights.tolist(),
        }

    def prepare_swap(self, img, face, identity):
        """计算替换脸及逆变换，供后续多个融合强度复用。"""
        crop, m = align(img, face[4:14].reshape(5, 2), 128)
        latent = np.asarray(identity, np.float32).reshape(1, -1) @ self.emap
        latent /= np.linalg.norm(latent) + 1e-12
        key = (
            id(self.net),
            img.shape,
            hashlib.sha256(img.tobytes() + face[4:14].tobytes() + latent.tobytes()).digest(),
        )
        if getattr(self, "_forward_key", None) == key:
            pred = self._forward_value
        else:
            blob = cv2.dnn.blobFromImage(crop, 1 / 255, (128, 128), swapRB=True)
            pred = self.net.run(
                None, {self.inputs[0]: blob, self.inputs[1]: latent.astype(np.float32)}
            )[0][0]
            self._forward_key = key
            self._forward_value = pred.copy()
        generated = np.uint8(np.clip(pred.transpose(1, 2, 0)[:, :, ::-1] * 255, 0, 255))
        inverse = cv2.invertAffineTransform(m)
        h, w = img.shape[:2]
        mask = np.ones((128, 128), np.float32)
        mask[:5] = 0
        mask[-5:] = 0
        mask[:, :5] = 0
        mask[:, -5:] = 0
        mask = cv2.GaussianBlur(mask, (15, 15), 3)
        mask = cv2.warpAffine(mask, inverse, (w, h))[:, :, None]
        points = cv2.transform(face[4:14].reshape(1, 5, 2), m)[0]
        return PreparedSwap(img, crop, generated, inverse, mask, points)

    def swap(
        self,
        img,
        face,
        identity,
        mask_mode="full",
        expression_alpha=0.0,
        local_expression_alpha=0.0,
    ):
        return self.prepare_swap(img, face, identity).render(
            local_expression_alpha, local_expression_alpha, expression_alpha
        )


class PreparedSwap:
    """保存同一替换结果的对齐坐标、软掩模和回填底图。"""
    def __init__(self, image, crop, generated, inverse, mask, points):
        self.image = image
        self.crop = crop
        self.generated = generated
        self.inverse = inverse
        self.mask = mask
        self.underlay = image * (1 - mask)
        self.points = points
        eyes = np.zeros((128, 128), np.float32)
        for point in points[:2]:
            center = tuple(np.round(point + np.array([0, -3])).astype(int))
            cv2.ellipse(eyes, center, (15, 11), 0, 0, 360, 1, -1)
        mouth = np.zeros_like(eyes)
        center = tuple(np.round(points[3:5].mean(0)).astype(int))
        cv2.ellipse(mouth, center, (23, 13), 0, 0, 360, 1, -1)
        self.eyes = cv2.GaussianBlur(eyes, (15, 15), 3)
        self.mouth = cv2.GaussianBlur(mouth, (15, 15), 3)
        self.combined = cv2.GaussianBlur(np.maximum(eyes, mouth), (15, 15), 3)

    def blend(self, generated, alpha):
        alpha = alpha[:, :, None]
        return np.uint8(np.clip(generated * (1 - alpha) + self.crop * alpha, 0, 255))

    def render(self, eye_alpha=0.0, mouth_alpha=0.0, expression_alpha=0.0):
        """逐步融合嘴部和眼口区域，并将生成脸逆变换回原图。"""
        if not all(0 <= v <= 1 for v in (eye_alpha, mouth_alpha, expression_alpha)):
            raise ValueError("Blend strengths must be in [0, 1]")
        generated = self.generated
        if expression_alpha:
            center = tuple(np.round(self.points[3:5].mean(0)).astype(int))
            radius = max(10, int(np.linalg.norm(self.points[3] - self.points[4]) * 0.75))
            mask = np.zeros((128, 128), np.float32)
            cv2.ellipse(mask, center, (radius, max(9, int(radius * 0.55))), 0, 0, 360, 1, -1)
            generated = self.blend(
                generated, cv2.GaussianBlur(mask, (15, 15), 3) * expression_alpha
            )
        if eye_alpha or mouth_alpha:
            alpha = (
                self.combined * eye_alpha
                if eye_alpha == mouth_alpha
                else np.clip(self.eyes * eye_alpha + self.mouth * mouth_alpha, 0, 1)
            )
            generated = self.blend(generated, alpha)
        h, w = self.image.shape[:2]
        warped = cv2.warpAffine(generated, self.inverse, (w, h))
        return np.uint8(np.clip(warped * self.mask + self.underlay, 0, 255))


class FERPlus:
    names = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear", "contempt"]

    def __init__(self, root=ROOT):
        self.net = session(pathlib.Path(root) / "models/emotion_ferplus.onnx", 2)

    def predict(self, img, face=None):
        if face is not None:
            x, y, w, h = face[:4]
            x0 = max(0, int(x))
            y0 = max(0, int(y))
            x1 = min(img.shape[1], int(x + w))
            y1 = min(img.shape[0], int(y + h))
            if x1 > x0 and y1 > y0:
                img = img[y0:y1, x0:x1]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        x = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)[None, None]
        scores = self.net.run(None, {self.net.get_inputs()[0].name: x})[0].flatten()
        p = np.exp(scores - scores.max())
        p /= p.sum()
        return int(p.argmax()), p
