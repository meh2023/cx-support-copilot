import traceback
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.checkpointer import get_checkpointer
from src.graph import build_graph
from src.tools import case_lookup


def main() -> None:
    g = build_graph(get_checkpointer())
    for cid in ("CASE-1006", "CASE-1004"):
        cfg = {"configurable": {"thread_id": f"smoke-{cid}"}}
        try:
            g.invoke({"case": case_lookup(cid)}, config=cfg)
            v = g.get_state(cfg).values
            print(cid, "route=", v.get("route"), "resp_len=", len(v.get("final_response") or ""))
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()