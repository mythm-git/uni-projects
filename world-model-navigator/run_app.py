from pathlib import Path
import os
import sys
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0, str(Path(__file__).parent / ".venv" / "Lib" / "site-packages"))
import uvicorn
if __name__ == "__main__":
    uvicorn.run("server:app", host="127.0.0.1", port=5173)
