"""Record the numerical environment next to the results: interpreter, platform, library versions, BLAS backend and threads.
Usage: python3 -I scripts/env_report.py -> results/env.json"""
import json, platform, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, scipy, sklearn, torch
import fedq.fl  # sets torch.set_num_threads(1), as in every run
from threadpoolctl import threadpool_info

out = {"python": sys.version, "platform": platform.platform(), "machine": platform.machine(), "numpy": np.__version__,
       "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
       "blas": [{k: v for k, v in d.items() if k in ("internal_api", "version", "num_threads", "architecture", "filepath")} for d in threadpool_info()]}
p = Path(__file__).resolve().parents[1] / "results" / "env.json"
p.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
