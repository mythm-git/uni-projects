from pathlib import Path
import torch
from world_model import WorldModel

def test_experimental_checkpoint_loads():
    path = Path(__file__).resolve().parents[1] / 'models' / 'experimental_model.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = WorldModel()
    model.load_state_dict(checkpoint['state_dict'])
    with torch.inference_mode():
        result = model(torch.zeros(1, 50))
    assert result.shape == (1, 4)
    assert torch.isfinite(result).all()
