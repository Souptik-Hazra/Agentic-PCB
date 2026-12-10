import numpy as np
import pytest
import torch

from backend.services.patchcore_service import PatchCoreService


def test_patchcore_rejects_zero_threshold_checkpoint(tmp_path):
    checkpoint = tmp_path / "invalid.pt"
    torch.save({
        "backbone_state_dict": {},
        "memory_bank": torch.ones((2, 384)),
        "threshold": 0.0,
        "input_size": PatchCoreService.INPUT_SIZE,
    }, checkpoint)

    with pytest.raises(ValueError, match="invalid anomaly threshold"):
        PatchCoreService(checkpoint, device="cpu")


def test_patchcore_predict_rejects_non_uint8_image():
    service = object.__new__(PatchCoreService)

    with pytest.raises(ValueError, match="RGB uint8"):
        service.predict(np.zeros((32, 32, 3), dtype=np.float32))


def test_patchcore_predict_rejects_grayscale_image():
    service = object.__new__(PatchCoreService)

    with pytest.raises(ValueError, match="RGB uint8"):
        service.predict(np.zeros((32, 32), dtype=np.uint8))
