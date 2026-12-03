from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import json
import os
import shutil
import tempfile

import numpy as np
import pandas as pd
from filelock import FileLock

G = 9.81
BASE = ["trial_id", "athlete_id", "test_date", "sport", "sex", "protocol", "profile",
        "mass_kg", "box_cm", "effective_drop_cm", "jump_cm", "contact_ms"]
NUM = BASE[7:]
GROUP = ["sport", "sex", "protocol", "box_cm"]
LABELS = {"rsi_m_s": "RSI (m/s)", "dri": "DRI (dimensionless)", "net_impulse_ns": "Net impulse (N·s)",
          "mean_grf_n": "Mean vertical GRF (N)", "mean_grf_bw": "Mean GRF / BW",
          "net_impulse_ns_kg": "Net impulse / kg (N·s/kg)"}
PROFILES = ["Short contact", "High rebound", "Balanced"]
PCTS = [10, 25, 50, 75, 90]
MIN_N = 20

def metrics(t, h, d, m):
    dv = np.sqrt(2*G*h) + np.sqrt(2*G*d)
    return dict(rsi_m_s=h/t, dri=(h+d)/(G*t**2), net_impulse_ns=m*dv,
                mean_grf_n=m*(G+dv/t), mean_grf_bw=1+dv/(G*t), net_impulse_ns_kg=dv)

def derive(df, source):
    df = df.copy()
    for k,v in metrics(df.contact_ms/1000, df.jump_cm/100, df.effective_drop_cm/100, df.mass_kg).items():
        df[k] = v
    df["entry_m_s"]=-np.sqrt(2*G*df.effective_drop_cm/100)
    df["takeoff_m_s"]=np.sqrt(2*G*df.jump_cm/100)
    df["braking_net_impulse_ns"]=-df.mass_kg*df.entry_m_s
    df["propulsive_net_impulse_ns"]=df.mass_kg*df.takeoff_m_s
    df["source"] = source
    return df

def simulate(n=100000, seed=42):
    rng = np.random.default_rng(seed)
    na = (n+19)//20
    a = np.arange(n)//20
    p = (np.arange(na)%3)[a]
    def personal(means, between, within):
        return np.array(means)[p]+rng.normal(0,between,na)[a]+rng.normal(0,within,n)
    mass = np.clip(personal([72,92,82],7,.3),45,140)
    box = np.take([20,30,40,50], np.arange(n)%4)
    df = pd.DataFrame(dict(trial_id=["S%07d"%i for i in range(n)], athlete_id=["A%05d"%i for i in a],
        test_date=(pd.Timestamp("2026-01-01")+pd.to_timedelta((np.arange(n)%20)//4,unit="D")).strftime("%Y-%m-%d"),
        sport="Simulation", sex="All", protocol="DJ", profile=np.array(PROFILES)[p],
        mass_kg=mass.round(2),box_cm=box,effective_drop_cm=(box*rng.uniform(.91,1.03,n)).round(2),
        jump_cm=np.clip(personal([29,45,37],4,2),10,90).round(2),
        contact_ms=np.clip(personal([145,220,180],13,7),100,300).round(2)))
    brake=np.clip(personal([65,100,85],7,4),40,155).round().astype(int)
    push=np.clip(personal([85,138,115],8,5),50,190).round().astype(int)
    bw=np.clip(personal([3.8,3.25,3.3],.22,.12),1.6,5.5)
    df["braking_ms"]=brake
    df["propulsion_ms"]=push
    df["propulsive_grf_bw"]=bw
    df["contact_ms"]=brake+push
    df["jump_cm"]=100*(G*(bw-1)*push/1000)**2/(2*G)
    return derive(df,"simulated")

def read_csv(path):
    # Keep athlete IDs such as 0007 intact.
    return pd.read_csv(path, sep=None, engine="python", dtype=str, keep_default_na=False, encoding="utf-8-sig")

def validate(df):
    df = df.copy()
    if df.empty: raise ValueError("The CSV has no trials.")
    if "source" in df and not df.source.eq("observed").all(): raise ValueError("This import accepts measured trials only.")
    df.columns = df.columns.str.strip()
    if "profile" not in df: df["profile"] = "Unassigned"
    missing = sorted(set(BASE)-set(df))
    if missing: raise ValueError("Missing columns: "+", ".join(missing))
    df=df[BASE].copy()
    for c in BASE:
        df[c]=df[c].astype(str).str.strip()
        if df[c].eq("").any(): raise ValueError("Missing value in "+c)
    if df.trial_id.duplicated().any(): raise ValueError("Each trial_id must be unique within the file.")
    df.test_date=pd.to_datetime(df.test_date,format="%Y-%m-%d",errors="raise").dt.strftime("%Y-%m-%d")
    for c in NUM:
        df[c]=pd.to_numeric(df[c].str.replace(",",".",regex=False),errors="raise").astype(float)
        if not np.isfinite(df[c]).all() or (df[c]<=0).any(): raise ValueError("Expected a finite positive value in "+c)
    return df

def norms(df):
    # One athlete contributes one median per metric per protocol stratum.
    athlete=df.groupby(GROUP+["athlete_id"],as_index=False)[list(LABELS)].median()
    rows=[]
    for key,part in athlete.groupby(GROUP,sort=True):
        for metric in LABELS:
            n=len(part)
            values=part[metric].quantile(np.array(PCTS)/100).to_numpy() if n>=MIN_N else [None]*len(PCTS)
            rows.append(dict(zip(GROUP,key))|{"source":df.source.iloc[0],"metric":metric,"n_athletes":n,
                "status":"ok" if n>=MIN_N else "small_group"}|dict(zip(["P"+str(p) for p in PCTS],values)))
    return pd.DataFrame(rows)

def latest(base,source):
    pointer=Path(base)/source/"latest.txt"
    return pointer.parent/pointer.read_text().strip() if pointer.exists() else None

def publish(base, source, incoming=None, n=100000, seed=42, initial=False):
    root=Path(base)/source
    root.mkdir(parents=True,exist_ok=True)
    with FileLock(str(root/"write.lock"),timeout=180):
        prev=latest(base,source)
        if initial and prev: return prev
        if source=="observed":
            new=validate(incoming)
            if prev:
                old=validate(read_csv(prev/"trials.csv"))
                left=old.set_index("trial_id")
                right=new.set_index("trial_id")
                same=left.index.intersection(right.index)
                if not left.loc[same].equals(right.loc[same]): raise ValueError("Conflicting trial ID. Check the original record.")
                new=new[~new.trial_id.isin(same)]
                if new.empty: return prev
                new=pd.concat([old,new],ignore_index=True)
            df=derive(new,source)
        else:
            df=simulate(n,seed)
        temp=Path(tempfile.mkdtemp(dir=root,prefix=".writing-"))
        try:
            summary=norms(df)
            df.to_csv(temp/"trials.csv",index=False)
            summary.to_csv(temp/"norms.csv",index=False)
            info={"source":source,"trial_count":len(df),"athlete_count":df.athlete_id.nunique(),
                  "created_utc":datetime.now(timezone.utc).isoformat(),"seed":seed if source=="simulated" else None,
                  "min_athletes":MIN_N,"g_m_s2":G,"schema_version":1}
            (temp/"manifest.json").write_text(json.dumps(info,indent=2))
            dest=root/("run-"+uuid4().hex)
            temp.rename(dest)
            pointer=root/".latest.tmp"
            pointer.write_text(dest.name)
            os.replace(pointer,root/"latest.txt")
            return dest
        finally:
            if temp.exists(): shutil.rmtree(temp)
