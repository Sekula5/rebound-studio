import json
import os
from pathlib import Path
from tempfile import SpooledTemporaryFile, TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd
import plotly
import plotly.io as pio
from shiny import App, reactive, render, ui

from model import LABELS, latest, publish, read_csv
from mechanics import Attempt, DEFAULTS, FIELDS, chart
from analysis_tools import ranks, result, report
from charts import AXES, BOUNDS, display_axis, landscape, scatter
from model import metrics
import plotly.graph_objects as go
from math import isfinite

HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get("REBOUND_DATA_DIR",HERE/"exports")).resolve()
STYLE="""body{background:#f4f4f1;color:#22262a}.navbar{background:#17191d!important;border-bottom:4px solid #ff7a00}.navbar-brand,.navbar .nav-link{color:#fff!important}.navbar .nav-link.active{box-shadow:inset 0 -2px #ff7a00}.btn-primary{background:#ae5100;border-color:#ae5100}.wrap{max-width:1360px;margin:18px auto;padding:0 12px}.pane{background:white;padding:18px;border-radius:8px;margin:12px 0}.toolbar{display:flex;gap:14px;align-items:flex-start;flex-wrap:wrap}.toolbar>.form-group{flex:1 1 145px;max-width:300px}.state{border-left:4px solid #ff7a00;padding:10px 14px;background:#fff}.navbar-brand{letter-spacing:-.04em;font-weight:700}iframe{width:100%;border:none}.smallprint{color:#555;font-size:.92rem}"""
def pane(*items):return ui.div(*items,class_="pane")
def bar(*items):return ui.div(*items,class_="toolbar")
def sel(id,label,choices,value=None):return ui.input_select(id,label,choices,selected=value)
def view(*items):return ui.div(*items,class_="wrap")

def settings(prefix, trial):
    def slider(k,label,lo,hi,v,step=1):
        return ui.input_slider(prefix+k,label,lo,hi,v,step=step)
    return ui.div(ui.h4("Trial "+prefix.upper()),bar(slider("mass","Body mass (kg)",45,140,trial.mass_kg),
        slider("drop","Effective drop (cm)",10,70,trial.effective_drop_cm)),
        bar(slider("brake","Braking (ms)",40,150,trial.braking_ms),slider("push","Propulsion (ms)",60,180,trial.propulsion_ms)),
        ui.panel_conditional("input.constraint === 'free'",slider("force","Mean propulsive GRF (BW)",1.6,5.8,round(trial.propulsive_grf_bw,2),.01)),class_="scenario")

STYLE += """.hero{background:#17242c;color:white;padding:24px clamp(16px,3vw,42px);border-radius:10px;margin-bottom:14px}.hero h2{font-size:clamp(24px,3.1vw,43px);letter-spacing:-.04em;margin:5px 0}.hero p{margin:0;color:#d4dfe5}.hero small{color:#ffac68}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.scenario{border-top:3px solid #e9781d;background:white;padding:16px;border-radius:5px}.scenario:nth-child(2){border-color:#386581}.scenario h4{font-weight:700}.scenario .form-group{max-width:none}.pane h3,.pane h4{letter-spacing:-.025em}.navbar .navbar-brand{color:white}.kpi{display:flex;flex-wrap:wrap;gap:16px;background:#e9edea;padding:14px;border-radius:6px}.kpi b{display:block;font-size:19px}.kpi small{color:#40535c}@media(max-width:700px){.pair{grid-template-columns:1fr}.wrap{padding:0 2px}.toolbar{gap:6px}}"""
app_ui=ui.page_navbar(
    ui.nav_panel("Contact lab",view(
        ui.div(ui.tags.small("Đorđe Sekulić · Drop-jump mechanics"),ui.h2("Same score, different contact."),
               ui.p("Two athletes can reach the same rebound height with different braking and propulsion strategies."),class_="hero"),
        pane(bar(sel("constraint","Rebound constraint",{"match":"Match rebound height","free":"Set propulsive force"}),
                 ui.panel_conditional("input.constraint === 'match'",ui.input_slider("target","Shared rebound height (cm)",10,70,40)),
                 sel("field","Trace",FIELDS,"grf_n")),ui.output_ui("pair_summary"),ui.output_ui("pair_plot"),
                 ui.p("Dotted lines mark zero velocity at the end of braking. All curves are modelled.",class_="smallprint")),
        ui.div(settings("a",DEFAULTS[0]),settings("b",DEFAULTS[1]),class_="pair"),
        pane(ui.download_button("traces","Export both modelled traces (CSV)"),ui.output_data_frame("pair_table")))),

    ui.nav_panel("Landscapes",view(pane(ui.h3("Drop-jump landscapes"),bar(sel("kind","View",{"surface":"3D surface","contour":"Contours","curve":"Cross-sections"},"surface"),sel("metric","Metric",LABELS,"dri"),sel("ax","X axis",AXES,"contact_ms"),ui.panel_conditional("input.kind !== 'curve'",sel("ay","Y axis",AXES,"jump_cm"))),
        bar(ui.input_slider("mass","Fixed mass (kg)",45,140,80),ui.input_slider("contact","Fixed contact (ms)",100,300,200),ui.input_slider("jump","Fixed rebound height (cm)",10,100,40)),
        ui.p("Sliders set the variables held constant. Four panels compare effective drops of 20, 30, 40 and 50 cm.",class_="smallprint"),
        ui.p("Click a contour or surface to pin the same coordinates at every effective drop. In cross-sections, click a curve to select its X value."),
        ui.output_ui("point_summary"),ui.output_ui("map_plot")))),
    ui.nav_panel("Data & export",view(pane(ui.h3("Cohort workspace"),sel("source","Active dataset for rankings, references and export",{"simulated":"Simulated trials","observed":"Measured trials"}),
        ui.panel_conditional("input.source === 'simulated'",bar(ui.input_numeric("thousands","Trials (thousands)",100,min=1,max=500,step=1),ui.input_numeric("seed","Seed",42,min=0,max=2147483647,step=1)),ui.input_action_button("generate","Generate and save",class_="btn-primary")),
        ui.panel_conditional("input.source === 'observed'",ui.input_file("csv","Measured trial summary CSV",accept=[".csv"]),bar(ui.input_action_button("load","Import and save",class_="btn-primary"),ui.download_button("template","Import template"))),
        ui.output_text("feedback")),pane(ui.h4("Current snapshot"),ui.output_text("state"),ui.download_button("bundle","Download team analysis (.zip)"),ui.output_data_frame("preview")))),
    ui.nav_panel("Rank analysis",view(pane(ui.output_text("quad_source"),bar(sel("qx","X metric",LABELS,"rsi_m_s"),sel("qy","Y metric",LABELS,"dri"),sel("box","Box height (cm)",{"all":"All"}),sel("profile","Profile",{"all":"All"})),ui.output_text("quad_summary"),ui.output_ui("quad_plot"),ui.h4("Largest RSI–DRI percentile shifts"),ui.output_text("agreement"),ui.output_data_frame("shift_table")))),
    ui.nav_panel("References",view(pane(ui.h3("Reference percentiles"),ui.output_text("norm_source"),sel("norm_metric","Metric",LABELS,"dri"),
        ui.p("Each athlete contributes one median per sport, sex, protocol and nominal box height. Percentiles are displayed for groups of at least 20 athletes."),ui.output_data_frame("norm_table")))),
    selected="Landscapes",title="Rebound Studio",header=ui.tags.style(STYLE),window_title="Rebound Studio",fillable=False)

def chart_frame(fig, post_script=None):
    doc=pio.to_html(fig,post_script=post_script,include_plotlyjs="/plotly/plotly.min.js",config={"responsive":True,"displaylogo":False},default_width="100%")
    return ui.tags.iframe(srcdoc=doc,height=str(fig.layout.height+24),title="Interactive chart")

def point_script(kind, x, y):
    # srcdoc shares its origin with the parent Shiny session.
    settings=json.dumps(dict(kind=kind,x=x,y=y))
    return "const settings="+settings+";" + r"""
    const graph=document.getElementById('{plot_id}');
    const send=(x,y)=>{
        const coords={[settings.x]:x};
        if(settings.kind!=='curve') coords[settings.y]=y;
        parent.Shiny.setInputValue('landscape_point',coords,{priority:'event'});
    };
    if(settings.kind==='contour'){
        let down;
        graph.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY]},true);
        window.addEventListener('pointerup',e=>{
            if(!down || e.button!==0 || Math.hypot(e.clientX-down[0],e.clientY-down[1])>5)return;
            down=null;
            const bounds=graph.getBoundingClientRect(),layout=graph._fullLayout;
            for(let i=1;i<=4;i++){
                const suffix=i===1?'':String(i);
                const xAxis=layout['xaxis'+suffix],yAxis=layout['yaxis'+suffix];
                const x=e.clientX-bounds.left-xAxis._offset,y=e.clientY-bounds.top-yAxis._offset;
                if(x>=0 && x<=xAxis._length && y>=0 && y<=yAxis._length){
                    send(xAxis.p2d(x),yAxis.p2d(y));break;
                }
            }
        },true);
    }else{
        graph.on('plotly_click',event=>{
            const p=event.points && event.points[0];
            if(p && Number.isFinite(p.x) && Number.isFinite(p.y))send(p.x,p.y);
        });
    }
    """

def server(input, output, session):
    workspace = TemporaryDirectory(prefix="rebound-session-")
    BASE = Path(workspace.name)
    session.on_ended(workspace.cleanup)
    version=reactive.value(0);message=reactive.value("")
    @reactive.calc
    def pair():
        trials=[]
        for prefix in ("a","b"):
            def param(k):return input[prefix+k]()
            push=int(param("push"))
            force=(1+(2*9.81*input.target()/100)**.5/(9.81*push/1000)
                   if input.constraint()=="match" else param("force"))
            trials.append(Attempt(param("mass"),param("drop"),int(param("brake")),push,force))
        return trials
    @render.ui
    def pair_plot():return chart_frame(chart(pair(),input.field()))
    @render.ui
    def pair_summary():
        a,b=[v.summary() for v in pair()]
        return ui.div(*[ui.div(ui.tags.small(label),ui.tags.b(f"{a[k]:.2f} / {b[k]:.2f}"))
               for k,label in [("entry_m_s","Entry velocity A/B (m/s)"),("rsi_m_s","RSI A/B (m/s)"),
                               ("dri","DRI A/B"),("jump_cm","Rebound A/B (cm)")]],class_="kpi")
    def trace_rows():return pd.concat([v.trace().assign(scenario=name,source="modelled") for v,name in zip(pair(),"AB")])
    @render.download(filename="modelled_contacts.csv")
    def traces():yield trace_rows().to_csv(index=False)
    @render.data_frame
    def pair_table():return render.DataGrid(pd.DataFrame([v.summary() for v in pair()],index=["A","B"]).rename_axis("trial").reset_index().round(3))
    @reactive.effect
    def init():
        if latest(BASE,"simulated") is None:
            publish(BASE,"simulated",initial=True)
        version.set(1)
    @reactive.calc
    def snapshot():
        version.get()
        return latest(BASE,input.source())
    @reactive.calc
    def data():
        p=snapshot()
        return pd.read_csv(p/"trials.csv",dtype={"athlete_id":str,"trial_id":str,"profile":str},keep_default_na=False) if p else pd.DataFrame()
    @reactive.effect
    @reactive.event(input.generate)
    def generate():
        try:
            k=input.thousands();seed=input.seed()
            if not (k and 1<=k<=500 and int(k)==k and seed is not None and 0<=seed<=2147483647 and int(seed)==seed):
                raise ValueError("Enter 1–500 whole thousands and an integer seed between 0 and 2147483647.")
            publish(BASE,"simulated",n=int(k)*1000,seed=int(seed))
            version.set(version.get()+1);message.set("Simulation saved. The Power BI snapshot is ready.")
        except (ValueError,OSError,TimeoutError) as e:message.set(str(e))
    @reactive.effect
    @reactive.event(input.load)
    def upload():
        try:
            if not input.csv():raise ValueError("Choose a CSV file.")
            old=latest(BASE,"observed")
            result=publish(BASE,"observed",read_csv(input.csv()[0]["datapath"]))
            version.set(version.get()+1);message.set("Import and export complete." if result!=old else "All trials already exist.")
        except (ValueError,OSError,TimeoutError) as e:message.set("Import stopped. "+str(e))
    @reactive.effect
    @reactive.event(input.source)
    def clear():message.set("")
    @render.text
    def feedback():return message.get()
    @render.text
    def state():
        p=snapshot()
        if not p:return "No measured trials yet. Download the template and import your CSV."
        info=json.loads((p/"manifest.json").read_text());return f"{info['trial_count']:,} trials · {info['athlete_count']:,} athletes · {p.parent}"
    selected = reactive.value(None)

    @reactive.effect
    @reactive.event(input.landscape_point)
    def pin_point():
        msg = input.landscape_point()
        if not isinstance(msg, dict):
            return
        if msg.get("clear") is True:
            selected.set(None)
            return
        values = {}
        for key, value in msg.items():
            if key not in AXES or not isinstance(value, (int, float)) or not isfinite(value):
                return
            lower, upper = BOUNDS[key]
            # Clicks arrive in display units. Fixed controls and the model use cm and ms.
            raw = value / display_axis(key, 1)
            values[key] = max(lower, min(upper, raw))
        if values:
            selected.set(values)

    @reactive.calc
    def pinned():
        values = selected.get()
        if not values:
            return None
        params = dict(mass_kg=input.mass(), contact_ms=input.contact(), jump_cm=input.jump())
        axes = [input.ax()] if input.kind()=="curve" else [input.ax(), input.ay()]
        for key in axes:
            if key in values:
                params[key] = values[key]
        scores = [metrics(params["contact_ms"]/1000, params["jump_cm"]/100, drop/100,
                          params["mass_kg"])[input.metric()] for drop in (20,30,40,50)]
        return params, scores

    @render.ui
    def point_summary():
        point = pinned()
        if point is None:
            return ui.div()
        params, scores = point
        return ui.div(ui.p(f"Pinned · {params['contact_ms']/1000:.3f} s contact · "
                           f"{params['jump_cm']/100:.3f} m jump · {params['mass_kg']:.1f} kg"),
            ui.div(*[ui.div(ui.tags.small(f"{d} cm drop"),ui.tags.b(f"{score:.3f}"))
                     for d,score in zip((20,30,40,50),scores)],class_="kpi"),
            ui.p(LABELS[input.metric()]),ui.tags.button("Clear point",type="button",class_="btn btn-default",
                onclick="Shiny.setInputValue('landscape_point',{clear:true},{priority:'event'})"))

    @render.ui
    def map_plot():
        kind,x,y=input.kind(),input.ax(),input.ay()
        try:
            fig=landscape(kind,input.metric(),x,y,dict(mass_kg=input.mass(),contact_ms=input.contact(),jump_cm=input.jump()))
        except ValueError as e:
            return ui.p(str(e))
        point=pinned()
        if point is not None:
            params,scores=point
            px,py=display_axis(x,params[x]),display_axis(y,params[y])
            for i,value in enumerate(scores):
                style=dict(mode="markers",showlegend=False,name=f"{20+10*i} cm drop",
                           marker=dict(color="#00ecdf",size=8,line=dict(color="#13252a",width=2)))
                if kind=="surface":
                    fig.add_trace(go.Scatter3d(x=[px],y=[py],z=[value],**style),row=i//2+1,col=i%2+1)
                elif kind=="contour":
                    fig.add_trace(go.Scatter(x=[px],y=[py],**style),row=i//2+1,col=i%2+1)
                else:
                    fig.add_trace(go.Scatter(x=[px],y=[value],**style))
        return chart_frame(fig, point_script(kind,x,y))
    @render.data_frame
    def preview():return render.DataGrid(data().head(100),height="280px")
    @reactive.effect
    def filters():
        df=data()
        for key,col,all_label in [("box","box_cm","All"),("profile","profile","All")]:
            values=sorted(df[col].unique()) if not df.empty else []
            ui.update_select(key,choices={"all":all_label}|{str(v):str(v) for v in values},selected="all")
    def source_label():return "Simulated trials" if input.source()=="simulated" else "Measured trials"
    @render.text
    def quad_source():return source_label()
    @render.text
    def norm_source():return "Synthetic reference distribution." if input.source()=="simulated" else "Internal reference distribution from measured trials."
    @reactive.calc
    def subset():
        df=data()
        if df.empty:return df
        if input.box() not in (None,"all"):df=df[df.box_cm.astype(str)==input.box()]
        if input.profile() not in (None,"all"):df=df[df.profile==input.profile()]
        return df
    @reactive.calc
    def ranked():
        df=subset()
        return ranks(df) if len(df) else df
    @render.text
    def agreement():return result(ranked())
    @render.data_frame
    def shift_table():
        df=ranked()
        if df.empty:return render.DataGrid(pd.DataFrame(columns=["No trials"]))
        top=df.dri_minus_rsi_pp.abs().nlargest(20).index
        return render.DataGrid(df.loc[top,["trial_id","athlete_id","box_cm","contact_ms","jump_cm","rsi_m_s_percentile","dri_percentile","dri_minus_rsi_pp"]].round(2))
    @render.text
    def quad_summary():
        df=subset()
        return f"{len(df):,} selected trials. Lines mark the selection medians. Up to 3,500 points shown."
    @render.ui
    def quad_plot():
        if subset().empty:return ui.p("No trials match this selection.")
        if input.qx()==input.qy():return ui.p("Select two different metrics.")
        return chart_frame(scatter(subset(),input.qx(),input.qy()))
    @render.data_frame
    def norm_table():
        p=snapshot()
        if not p:return render.DataGrid(pd.DataFrame(columns=["No measured trials"]))
        df=pd.read_csv(p/"norms.csv")
        return render.DataGrid(df[df.metric==input.norm_metric()].round(3),filters=True)
    @render.download(filename="rebound_import.csv")
    def template():yield (HERE/"import_template.csv").read_bytes()
    @render.download(filename=lambda:"rebound_"+input.source()+".zip")
    def bundle():
        p=snapshot()
        with SpooledTemporaryFile(max_size=8000000) as f:
            with ZipFile(f,"w",ZIP_DEFLATED,compresslevel=3) as z:
                if p:
                    for name in ("trials.csv","norms.csv","manifest.json"):z.write(p/name,name)
                else:z.write(HERE/"import_template.csv","import_template.csv")
                selection=f"{source_label()} | box: {input.box()} | profile: {input.profile()}"
                analysis=ranked()
                z.writestr("team_briefing.html",report(pair(),analysis,selection))
                z.writestr("selected_ranks.csv",analysis.to_csv(index=False))
                z.writestr("modelled_contact_samples.csv",trace_rows().to_csv(index=False))
                z.writestr("modelled_scenarios.csv",pd.DataFrame([a.summary() for a in pair()],index=["A","B"]).rename_axis("scenario").to_csv())
                z.write(HERE/"README.md","README.md")
            f.seek(0)
            while chunk:=f.read(1048576):yield chunk

app=App(app_ui,server,static_assets={"/plotly":Path(plotly.__file__).parent/"package_data"})
