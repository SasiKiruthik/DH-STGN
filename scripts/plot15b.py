"""Draw all audited epochs directly from recorded metrics. No smoothing or extrapolation."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]/"reports/learning"
PANELS = [
    ("score","Composite validation MAE"),("hourly","Hourly visit MAE"),("event","Event visit MAE"),
    ("H1","Station MAE · H1"),("H2","Station MAE · H2"),("H3","Station MAE · H3"),
    ("loss","Total training objective"),("arrival","Arrival likelihood loss"),
    ("station","Station likelihood loss"),("severe_classification","Severe classification"),
    ("hierarchy","Hierarchical consistency"),("severe_probability_consistency","Severe agreement"),
    ("independent_departure","Independent departure"),("norm","Mean gradient norm before clipping"),
    ("lr_end","End learning rate")]


def render(data):
    rows = data["epochs"]
    count = len(rows)
    chosen = data["selected"]
    best = data["best"]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 1650" width="1440" height="1650">',
             '<title>DH-STGN seed 42 training and validation</title>',
             '<rect width="100%" height="100%" fill="#f2f5f7"/>',
             '<g font-family="Segoe UI,Arial,sans-serif" fill="#16324a">']
    def label(x,y,value,size=15,anchor="start",weight=400):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{value}</text>')
    label(42,56,"DH-STGN   /   Seed 42",35,weight=700)
    label(42,96,f"{count} epochs    •    Best composite MAE {best:.4f} min at epoch {chosen}    •    Gold marks the selected epoch",20)
    label(42,128,"Horizontal axis shows epoch. Validation errors in minutes. Training terms show per-update means before weighting, except the weighted total.",16)
    for index,(key,title) in enumerate(PANELS):
        x,y = 32+462*(index%3),156+294*(index//3)
        parts.append(f'<rect x="{x}" y="{y}" width="448" height="278" rx="12" fill="white"/>')
        label(x+20,y+34,title,20,weight=600)
        values = [r[key] for r in rows]
        low,high = min(values),max(values)
        pad = (high-low)*.09 if high>low else 1
        low,high = low-pad,high+pad
        left,top = x+88,y+64
        color = "#046e73" if index<6 else "#4057ad"
        def xp(n):
            return left+(n-1)*328/(count-1)
        def yp(v):
            return top+164*(high-v)/(high-low)
        for tick in range(3):
            v = low+tick*(high-low)/2
            parts.append(f'<path d="M{left} {yp(v)}h328" stroke="#dae2e7"/>')
            label(left-8,yp(v)+5,f"{v:.4g}",13,"end")
        for n in sorted({1,count,*range(5,count-1,5)}):
            label(xp(n),top+189,n,13,"middle")
        points = " ".join(f"{xp(j)},{yp(v)}" for j,v in enumerate(values,1))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.6"/>')
        for j,v in enumerate(values,1):
            fill = "#df9211" if j==chosen else color
            radius = 5 if j==chosen else 2.4
            parts.append(f'<circle cx="{xp(j)}" cy="{yp(v)}" r="{radius}" fill="{fill}"><title>Epoch {j} · {v:.8g}</title></circle>')
    return "\n".join(parts+["</g></svg>"])


if __name__ == "__main__":
    data = json.loads((BASE/"task15b_measurements.json").read_text())
    with (BASE/"task15b_curves.svg").open("x",encoding="utf8") as out:
        out.write(render(data))
