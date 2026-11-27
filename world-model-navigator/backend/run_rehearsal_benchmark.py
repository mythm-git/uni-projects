import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '.venv' / 'Lib' / 'site-packages'))
from rehearsal_benchmark import main
main()
