"""Exploratory reverse prefix only. Retain already collected token lists until after timing."""
from pathlib import Path
import sys,json
import replay
def main():
    if "--limit" not in sys.argv or "--out" not in sys.argv:
        raise ValueError("prefix-only diagnostic")
    n=int(sys.argv[sys.argv.index("--limit")+1])
    out=Path(sys.argv[sys.argv.index("--out")+1])
    ids={}
    original=replay.summary
    def remember(record,output,cap,reason):
        original(record,output,cap,reason)
        ids[record['index']]=output
    replay.summary=remember
    replay.main()
    if "--dry-run" not in sys.argv:
        if set(ids)!=set(range(n)):raise ValueError("incomplete stream")
        with (out/"prefix-ids.jsonl").open("x") as f:
            for i in range(n):print(json.dumps([i,ids[i]],separators=(',',':')),file=f)
if __name__=="__main__":
    main()
