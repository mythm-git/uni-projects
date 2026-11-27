import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / '.venv' / 'Lib' / 'site-packages'))
from evaluate_models import main
main()
