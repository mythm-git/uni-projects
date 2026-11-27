from pathlib import Path
import subprocess
import tempfile
html=(Path(__file__).resolve().parents[1] / 'frontend' / 'index.html').read_text(encoding='utf-8')
script=html.split('<script>',1)[1].split('</script>',1)[0]
with tempfile.TemporaryDirectory() as d:
    path=Path(d)/'frontend.js'
    path.write_text(script,encoding='utf-8')
    subprocess.run(['node','--check',str(path)],check=True)
print('Frontend JavaScript syntax OK')
