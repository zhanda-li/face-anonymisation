import pytest

torch = pytest.importorskip("torch")

from expression.model import build_model
from expression.predict import tta_variants
from expression.pretrained_train import RandomGaussianBlur


def test_expression_model_output_shape() -> None:
    model = build_model()
    inputs = torch.zeros((2, 1, 48, 48))
    outputs = model(inputs)
    assert outputs.shape == (2, 7)


def test_seresnet_output_shape() -> None:
    model = build_model("fer_se_resnet")
    inputs = torch.zeros((2, 1, 48, 48))
    outputs = model(inputs)
    assert outputs.shape == (2, 7)


def test_tta_variant_counts() -> None:
    inputs = torch.zeros((1, 1, 48, 48))
    assert len(tta_variants(inputs, "none")) == 1
    assert len(tta_variants(inputs, "flip")) == 2
    assert len(tta_variants(inputs, "flip_shift")) == 10
    assert len(tta_variants(inputs, "flip_rotate")) == 6


def test_pretrained_resnet18_factory_shape() -> None:
    model = build_model(
        "fer_resnet18_pretrained",
        0.25,
        pretrained=False,
    )
    outputs = model(torch.zeros((2, 3, 112, 112)))
    assert outputs.shape == (2, 7)


def test_efficientnet_b0_factory_shape() -> None:
    model = build_model(
        "fer_efficientnet_b0",
        0.25,
        pretrained=False,
    )
    outputs = model(torch.zeros((2, 3, 112, 112)))
    assert outputs.shape == (2, 7)


def test_hsemotion_b0_factory_shape() -> None:
    model = build_model("fer_hsemotion_b0", 0.30)
    outputs = model(torch.zeros((2, 3, 160, 160)))
    assert outputs.shape == (2, 7)


def test_resnet34_factory_shape() -> None:
    model = build_model(
        "fer_resnet34_pretrained",
        0.30,
        pretrained=False,
    )
    outputs = model(torch.zeros((2, 3, 112, 112)))
    assert outputs.shape == (2, 7)


def test_random_gaussian_blur_preserves_image_size() -> None:
    from PIL import Image

    transform = RandomGaussianBlur(
        probability=1.0,
        radius_min=0.25,
        radius_max=0.70,
    )
    image = Image.new("L", (48, 48), color=128)
    assert transform(image).size == image.size
