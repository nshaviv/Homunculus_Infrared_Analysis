"""Trace sky positions through the Steffen (2014) STL. Claude, 2026-11-23.
Assumes STL units of 1e17 cm, polar axis z, LOS l=(sin41,0,cos41) as in
calculate_area2_two_wall_los_response.py (observer toward -l)."""
import struct, numpy as np, sys
from pathlib import Path
STL = Path(__file__).resolve().parents[4] / "homunculus-IR-smith/output/Eta_Car_Homunuculus_model.stl"
f = open(STL, "rb"); f.read(80); n = struct.unpack("<I", f.read(4))[0]
d = np.frombuffer(f.read(n*50), dtype=np.dtype([("n","<3f4"),("v","<9f4"),("a","<u2")]))
V = d["v"].reshape(-1,3,3).astype(float)
i = np.deg2rad(41); L = np.array([np.sin(i),0,np.cos(i)]); P = np.array([-np.cos(i),0,np.sin(i)]); Y = np.array([0,1.,0])
ARC = 2300*3.0856775814913673e18/206264.806/1e17   # STL units per arcsec
def hits(o):
    e1=V[:,1]-V[:,0]; e2=V[:,2]-V[:,0]; h=np.cross(L,e2); a=(e1*h).sum(1)
    ok=np.abs(a)>1e-12; fa=np.where(ok,1/np.where(ok,a,1),0); s=o-V[:,0]
    u=fa*(s*h).sum(1); q=np.cross(s,e1); v=fa*(q@L); t=fa*(q*e2).sum(1)
    m=ok&(u>=0)&(v>=0)&(u+v<=1); return np.sort(t[m])
def describe(o, t):
    out=[]
    for tt in t:
        X=o+tt*L; r=np.linalg.norm(X); out.append((round(np.degrees(np.arcsin(X[2]/r)),1), round(r,3)))
    return out
F=np.array([0.471913140,-0.365572188,-3.385451418])
o=F-(F@L)*L; print("GPT ray sky: polar %.2f\" transverse %.2f\"" % (o@P/ARC, o@Y/ARC), describe(o-5*L, hits(o-5*L)))
for p in (-3.75,-5.04,-6.32):
  for tr in (-1.28,0,1.28):
    o=(p*P+tr*Y)*ARC - 6*L; h=hits(o)
    print("sky polar %.2f tr %.2f:"%(p,tr), "crossings (lat, r/1e17cm):", describe(o,h))
