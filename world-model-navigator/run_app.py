from pathlib import Path
import os
import sys
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0, str(Path(__file__).parent / "backend"))
sys.path.insert(0, str(Path(__file__).parent / ".venv" / "Lib" / "site-packages"))
import uvicorn
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5173)
    uvicorn.run("server:app", host="127.0.0.1", port=parser.parse_args().port)
