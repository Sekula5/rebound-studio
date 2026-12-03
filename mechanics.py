"""Vertical point-mass scenario; durations and phase-mean GRF are assumptions."""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from model import G, metrics

@dataclass(frozen=True)
class Attempt:
    mass_kg: float
    effective_drop_cm: float
    braking_ms: int
    propulsion_ms: int
    propulsive_grf_bw: float

    def summary(self):
        t=(self.braking_ms+self.propulsion_ms)/1000
        d=self.effective_drop_cm/100
        entry=-np.sqrt(2*G*d)
        takeoff=G*(self.propulsive_grf_bw-1)*self.propulsion_ms/1000
        h=takeoff**2/(2*G)
        return asdict(self)|dict(contact_ms=t*1000,entry_m_s=entry,takeoff_m_s=takeoff,jump_cm=h*100,
            braking_net_impulse_ns=-entry*self.mass_kg,propulsive_net_impulse_ns=takeoff*self.mass_kg)|metrics(t,h,d,self.mass_kg)

    def trace(self):
        r=self.summary()
        frames=[]
        for braking,ms,v0 in [(True,self.braking_ms,r["entry_m_s"]),(False,self.propulsion_ms,0)]:
            duration=ms/1000
            phase=np.linspace(0,1,ms+1)
            # Baseline rises from zero to 2 BW at reversal, then falls to zero.
            # The sine term has the exact phase impulse required by the scenario.
            direction=1 if braking else -1
            delta=-v0 if braking else r["takeoff_m_s"]
            amp=np.pi*delta/(2*G*duration)
            baseline=2*phase if braking else 2*(1-phase)
            bw=baseline+amp*np.sin(np.pi*phase)
            vel=v0+G*duration*(direction*(phase**2-phase)+amp*(1-np.cos(np.pi*phase))/np.pi)
            pos=v0*duration*phase+G*duration**2*(direction*(phase**3/3-phase**2/2)+amp*(phase-np.sin(np.pi*phase)/np.pi)/np.pi)
            if frames:pos+=frames[0].com_cm.iloc[-1]/100
            f=pd.DataFrame(dict(time_ms=np.arange(ms+1)+(0 if braking else self.braking_ms),phase="braking" if braking else "propulsion",
                                grf_bw=bw,grf_n=bw*self.mass_kg*G,velocity_m_s=vel,com_cm=pos*100))
            frames.append(f if braking else f.iloc[1:])
        return pd.concat(frames,ignore_index=True)

FIELDS={"grf_n":"Vertical GRF (N)","grf_bw":"Vertical GRF (BW)","velocity_m_s":"COM velocity (m/s)","com_cm":"COM displacement (cm)"}
DEFAULTS=[Attempt(80,30,70,130,1+np.sqrt(2*G*.4)/(.130*G)),Attempt(80,30,110,90,1+np.sqrt(2*G*.4)/(.090*G))]
def chart(pair,field):
    fig=go.Figure()
    for a,name,color,dash in zip(pair,["A","B"],["#d56000","#254e6b"],["solid","dash"]):
        t=a.trace()
        fig.add_scatter(x=t.time_ms,y=t[field],name=f"Trial {name}",mode="lines",line=dict(color=color,width=3,dash=dash))
        fig.add_vline(x=a.braking_ms,line=dict(color=color,width=1,dash="dot"))
    fig.update_layout(template="plotly_white",height=355,margin=dict(l=48,r=20,t=20,b=48),hovermode="x unified",
        legend=dict(orientation="h"),xaxis_title="Time from touchdown (ms)",yaxis_title=FIELDS[field])
    return fig
