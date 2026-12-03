import html
import numpy as np
import pandas as pd
from plotly.io import to_html
from mechanics import FIELDS, chart
from charts import scatter

def ranks(df):
    out=df.copy()
    for metric in ["rsi_m_s","dri"]:
        out[metric+"_percentile"]=out[metric].rank(pct=True,method="average")*100
    out["dri_minus_rsi_pp"]=out.dri_percentile-out.rsi_m_s_percentile
    return out

def result(df):
    if df.empty:return "No matching trials."
    x,y=df.rsi_m_s_percentile,df.dri_percentile
    rho=x.corr(y) if x.nunique()>1 and y.nunique()>1 else np.nan
    top=x>=90
    overlap=(y[top]>=90).mean()*100 if top.any() else np.nan
    def fmt(v,unit,places):return f"{v:.{places}f}{unit}" if np.isfinite(v) else "undefined"
    return (f"{len(df):,} trials · {df.athlete_id.nunique():,} athletes · Spearman ρ {fmt(rho,'',2)} · "
            f"{fmt(overlap,'%',1)} of RSI top-decile trials also reach the DRI top decile.")

def report(pair,df,cohort):
    fig=chart(pair,"grf_n")
    t=[a.trace() for a in pair]
    buttons=[dict(label=v,method="update",args=[{"y":[row[k].tolist() for row in t]},{"yaxis.title.text":v}]) for k,v in FIELDS.items()]
    fig.update_layout(updatemenus=[dict(buttons=buttons,x=0,y=1.25)],margin_t=65,height=410)
    config=dict(responsive=True,displaylogo=False)
    trace=to_html(fig,include_plotlyjs=True,full_html=False,config=config)
    sc=to_html(scatter(df,"rsi_m_s","dri"),include_plotlyjs=False,full_html=False,config=config) if len(df) else ""
    rows=[]
    for k,label in [('mass_kg','Mass (kg)'),('effective_drop_cm','Effective drop (cm)'),('braking_ms','Braking (ms)'),('propulsion_ms','Propulsion (ms)'),('entry_m_s','Entry velocity (m/s)'),('jump_cm','Jump height (cm)'),('rsi_m_s','RSI (m/s)'),('dri','DRI')]:
        rows.append(f"<tr><td>{label}</td>"+''.join(f"<td>{a.summary()[k]:.2f}</td>" for a in pair)+"</tr>")
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rebound Studio | Research briefing</title><style>body{margin:0;background:#f4f3ef;color:#19252b;font:16px/1.55 system-ui}main{max-width:1000px;margin:auto;padding:24px}header{background:#19252b;color:white;border-bottom:5px solid #ff8018;padding:22px 6vw}h1{margin:0;letter-spacing:-.04em}h2{margin-top:32px}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:7px;border-bottom:1px solid #ccc}section{background:white;padding:15px;margin:16px 0}small{color:#ccdae0}</style>
<header><small>Đorđe Sekulić · Research prototype</small><h1>Rebound Studio</h1></header><main><h2>What can two rebound scores tell us about a contact?</h2>
<p>Compare two modelled contacts below. Switch between force, velocity and displacement. Vertical guides mark the end of braking.</p>'''+trace+"<table><tr><th>Scenario input / output</th><th>Trial A</th><th>Trial B</th></tr>"+''.join(rows)+"</table><h2>Ranking agreement</h2><p>"+html.escape(cohort)+"</p><p>"+html.escape(result(df))+"</p>"+sc+'''<section><b>Interpretation</b><p>Both indices use contact time and rebound height. DRI additionally uses effective drop height. Rank shifts describe sensitivity to task conditions. A useful empirical next step is to compare within-athlete repeatability and between-session rank stability within standardised protocols.</p>
<p>The curves are analytical scenarios with prescribed phase durations and impulses. Imported trial summaries cannot identify a unique measured force trace. Reference percentiles from simulated trials describe the generator.</p></section>
<p>Methods: <a href="https://doi.org/10.24018/ejsport.2026.5.1.9272">Brooks · DRI</a> · <a href="https://github.com/mladenjovanovic/vjsim">Jovanović · vjsim</a></p></main></html>'''
