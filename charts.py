import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from model import metrics, LABELS

SCALE=[[0,"#212838"],[.22,"#584459"],[.45,"#ab5640"],[.72,"#ff7a00"],[1,"#ffe3b4"]]
AXES={"contact_ms":"Contact time (s)","jump_cm":"Jump height (m)","mass_kg":"Body mass (kg)"}
BOUNDS={"contact_ms":(100,300),"jump_cm":(10,100),"mass_kg":(45,140)}
def display_axis(key, values):
    return values / {"contact_ms":1000,"jump_cm":100,"mass_kg":1}[key]

def landscape(kind,metric,x,y,fixed):
    if kind=="curve":
        xs=np.linspace(*BOUNDS[x],150)
        params=dict(fixed);params[x]=xs
        fig=go.Figure()
        for drop,color,dash in zip([20,30,40,50],["#252a30","#ae490a","#db7600","#7e667a"],["solid","dash","dot","dashdot"]):
            ys=metrics(params["contact_ms"]/1000,params["jump_cm"]/100,drop/100,params["mass_kg"])[metric]+np.zeros_like(xs)
            fig.add_scatter(x=display_axis(x,xs),y=ys,mode="lines",name=f"Drop {drop} cm",line=dict(color=color,dash=dash))
        fig.update_layout(template="plotly_white",height=470,xaxis_title=AXES[x],yaxis_title=LABELS[metric],hovermode="x unified",legend_orientation="h")
        return fig
    if x==y: raise ValueError("Select different X and Y axes.")
    surface=kind=="surface"
    box=[20,30,40,50]
    fig=make_subplots(rows=2,cols=2,specs=[[{"type":"surface" if surface else "xy"}]*2 for _ in range(2)],
                      subplot_titles=[f"Effective drop {v} cm" for v in box],vertical_spacing=.15,horizontal_spacing=.09)
    xs=np.linspace(*BOUNDS[x],46);ys=np.linspace(*BOUNDS[y],46)
    X,Y=np.meshgrid(xs,ys)
    params=dict(fixed);params.update({x:X,y:Y})
    # Identical limits across panels and mass-slider changes.
    cap=metrics(.1,1,.5,140)[metric]
    for j,d in enumerate(box):
        Z=metrics(params["contact_ms"]/1000,params["jump_cm"]/100,d/100,params["mass_kg"])[metric]+np.zeros_like(X)
        common=dict(x=display_axis(x,xs),y=display_axis(y,ys),z=Z,coloraxis="coloraxis",hovertemplate=AXES[x]+": %{x:.3f}<br>"+AXES[y]+": %{y:.2f}<br>"+LABELS[metric]+": %{z:.2f}<extra></extra>")
        trace=go.Surface(**common) if surface else go.Contour(**common,contours=dict(start=0,end=cap,size=cap/22,coloring="fill"),line_width=.4)
        row,col=divmod(j,2)
        fig.add_trace(trace,row=row+1,col=col+1)
        if surface:
            scene="scene"+(str(j+1) if j else "")
            fig.update_layout(**{scene:dict(xaxis_title=AXES[x],yaxis_title=AXES[y],zaxis=dict(title=LABELS[metric],range=[0,cap]))})
        else:
            fig.update_xaxes(title_text=AXES[x],row=row+1,col=col+1)
            fig.update_yaxes(title_text=AXES[y],row=row+1,col=col+1)
    fig.update_layout(coloraxis=dict(colorscale=SCALE,cmin=0,cmax=cap,colorbar=dict(title="Scale",thickness=12)),
                      height=710,margin=dict(l=42,r=25,t=42,b=45),template="plotly_white",
                      uirevision=f"{kind}_{metric}_{x}_{y}")
    return fig

def scatter(df,x,y):
    sample=df.sample(min(len(df),3500),random_state=83)
    fig=go.Figure()
    for i,(profile,p) in enumerate(sample.groupby("profile")):
        fig.add_scattergl(x=p[x],y=p[y],mode="markers",name=profile,marker=dict(size=5,opacity=.6,color=["#ff7a00","#304b64","#a95d86","#268278"][i%4]),
            customdata=p[["athlete_id","mass_kg","box_cm"]].astype(str).values,
            hovertemplate="ID %{customdata[0]} · %{customdata[1]} kg · box %{customdata[2]} cm<br>%{x:.2f} / %{y:.2f}<extra></extra>")
    fig.add_vline(x=df[x].median(),line_dash="dot");fig.add_hline(y=df[y].median(),line_dash="dot")
    fig.update_layout(template="plotly_white",xaxis_title=LABELS[x],yaxis_title=LABELS[y],height=500,
                      margin=dict(l=50,r=20,t=25,b=50),legend_orientation="h")
    return fig
