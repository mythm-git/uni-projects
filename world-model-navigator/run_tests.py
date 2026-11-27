import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / '.venv' / 'Lib' / 'site-packages'))
import pytest
raise SystemExit(pytest.main(sys.argv[1:]))
