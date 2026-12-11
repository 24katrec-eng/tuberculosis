from __future__ import annotations
import argparse, json, subprocess
from pathlib import Path
import pandas as pd


def main():
    p=argparse.ArgumentParser(description="Inspect a COUGHVID metadata CSV and audio directory without assigning TB labels.")
    p.add_argument("--metadata", required=True, help="Path to the metadata CSV from your downloaded COUGHVID release")
    p.add_argument("--audio-dir", required=True); p.add_argument("--out", default="outputs/reports/coughvid_inspection.json")
    a=p.parse_args(); df=pd.read_csv(a.metadata); root=Path(a.audio_dir)
    files=[f for f in root.rglob("*") if f.is_file() and f.suffix.lower() in {".ogg",".webm",".wav",".mp3",".m4a"}]
    ext={}
    for f in files: ext[f.suffix.lower()]=ext.get(f.suffix.lower(),0)+1
    duration=[]; rates=[]; failed=0
    for f in files:
        try:
            raw=subprocess.run(["ffprobe","-v","error","-show_entries","format=duration:stream=sample_rate","-of","json",str(f)],capture_output=True,text=True,check=True)
            info=json.loads(raw.stdout); duration.append(float(info.get("format",{}).get("duration",0)))
            rates.extend(int(s["sample_rate"]) for s in info.get("streams",[]) if s.get("sample_rate"))
        except Exception: failed+=1
    report={"metadata_path":str(a.metadata),"metadata_rows":len(df),"metadata_columns":list(df.columns),
            "metadata_missing_values":{k:int(v) for k,v in df.isna().sum().items()},"audio_files":len(files),
            "audio_extensions":ext,"ffprobe_failures":failed,
            "duration_seconds":{"min":min(duration) if duration else None,"median":float(pd.Series(duration).median()) if duration else None,"max":max(duration) if duration else None},
            "sample_rate_counts":pd.Series(rates).value_counts().to_dict(),
            "research_note":"COUGHVID does not provide microbiologically confirmed TB labels. No TB target was inferred."}
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(report,indent=2,default=str),encoding="utf-8")
    print(json.dumps(report,indent=2,default=str)); print(f"Saved: {out}")
if __name__=="__main__": main()
