import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / '.venv' / 'Lib' / 'site-packages'))
from collision_experiment import main
main()
