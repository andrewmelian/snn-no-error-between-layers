"""Closed-form local learning step in custom Metal kernels.

Because no gradient crosses a layer or a time step, the whole backward pass of a layer is
    delta = local_error(readout cell) * surrogate(membrane)      -> batch-norm adjoint
    dW    = presynaptic spikes (x) delta
so autodiff is not needed. Convolutions use Winograd F(4x4,3x3): input spikes are 0/1, so their
transform is small integers and exact in float16, and multiplications drop 4x.

`python fast.py` checks every gradient against plain autodiff (model.py) and prints the speed-up.
"""
import math
import os
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M

F16, F32 = mx.float16, mx.float32

HDR = """
inline void Bt(thread float* d, int s) {
    float d0=d[0], d1=d[s], d2=d[2*s], d3=d[3*s], d4=d[4*s], d5=d[5*s];
    float a=d4-4*d2, b=d3-4*d1, c=d4-d2, e=2*(d3-d1);
    d[0]=4*d0-5*d2+d4; d[s]=a+b; d[2*s]=a-b; d[3*s]=c+e; d[4*s]=c-e; d[5*s]=4*d1-5*d3+d5;
}
inline float4 At(float d0, float d1, float d2, float d3, float d4, float d5) {
    float p=d1+d2, m=d1-d2, q=d3+d4, n=d3-d4;
    return float4(d0+p+q, m+2*n, p+4*q, m+8*n+d5);
}
inline void Aup(float4 d, thread float* e, int s) {
    float p=d.x+d.z, q=d.y+d.w, r=d.x+4*d.z, t=2*d.y+8*d.w;
    e[0]=d.x; e[s]=p+q; e[2*s]=p-q; e[3*s]=r+t; e[4*s]=r-t; e[5*s]=d.w;
}
inline void Bf(thread float* g, int s) {
    float g0=g[0], g1=g[s], g2=g[2*s], g3=g[3*s], g4=g[4*s], g5=g[5*s];
    g[0]=4*g0; g[s]=4*(g2-g1+g5)+2*(g4-g3); g[2*s]=-5*g0-4*(g1+g2)-g3-g4;
    g[3*s]=g1-g2+2*(g3-g4)-5*g5; g[4*s]=g0+g1+g2+g3+g4; g[5*s]=g5;
}
inline void Gf(float a, float b, float c, thread float* r) {
    float s=(a+c)/6, t=a/24+c/6;
    r[0]=a/4; r[1]=-s-b/6; r[2]=-s+b/6; r[3]=t+b/12; r[4]=t-b/12; r[5]=c;
}
inline void Gt(thread float* d, int s, thread float* r) {
    float p=d[s]+d[2*s], q=d[3*s]+d[4*s];
    r[0]=d[0]/4-p/6+q/24; r[1]=(d[2*s]-d[s])/6+(d[3*s]-d[4*s])/12; r[2]=-p/6+q/6+d[5*s];
}
inline float sur(float v, float w) { return max(0.0f, 1.0f - fabs(v)/w)/w; }
"""

# spikes [B,H,H,C] -> [36, tiles, C]
_win_in = mx.fast.metal_kernel("win_in", ["x"], ["o"], header=HDR, source="""
    uint c=thread_position_in_grid.x; int tx=thread_position_in_grid.y, k=thread_position_in_grid.z;
    int th=H/4, ty=k%th, b=k/th;
    float d[36];
    for (int i=0;i<6;i++) for (int j=0;j<6;j++) {
        int y=ty*4-1+i, z=tx*4-1+j;
        d[i*6+j] = (y>=0 && y<H && z>=0 && z<H) ? float(x[((b*H+y)*H+z)*C+c]) : 0.0f;
    }
    for (int i=0;i<6;i++) Bt(d+i*6,1);
    for (int j=0;j<6;j++) Bt(d+j,6);
    size_t tile=k*th+tx, NT=size_t(BB)*th*th;
    for (int f=0;f<36;f++) o[(f*NT+tile)*C+c]=half(d[f]);
""")

# [36, tiles, C] -> current [B,H,H,C] (or max-pooled [B,H/2,H/2,C] + argmax), and per-tile moments
_win_out = mx.fast.metal_kernel("win_out", ["y"], ["o", "am", "s1", "s2"], header=HDR, source="""
    uint c=thread_position_in_grid.x; int tx=thread_position_in_grid.y, k=thread_position_in_grid.z;
    int th=H/4, ty=k%th, b=k/th;
    size_t tile=k*th+tx, NT=size_t(BB)*th*th;
    float d[36]; float4 r[6];
    for (int f=0;f<36;f++) d[f]=float(y[(f*NT+tile)*C+c]);
    for (int j=0;j<6;j++) r[j]=At(d[j],d[6+j],d[12+j],d[18+j],d[24+j],d[30+j]);
    float a=0, q=0;
    if (POOL) {
        float4 u[4];
        for (int i=0;i<4;i++) u[i]=At(r[0][i],r[1][i],r[2][i],r[3][i],r[4][i],r[5][i]);
        for (int i=0;i<2;i++) for (int j=0;j<2;j++) {
            float v=u[2*i][2*j]; uchar w=0;
            if (u[2*i][2*j+1]>v) { v=u[2*i][2*j+1]; w=1; }
            if (u[2*i+1][2*j]>v) { v=u[2*i+1][2*j]; w=2; }
            if (u[2*i+1][2*j+1]>v) { v=u[2*i+1][2*j+1]; w=3; }
            size_t id=((size_t(b)*(H/2)+ty*2+i)*(H/2)+tx*2+j)*C+c;
            v=float(half(v)); o[id]=half(v); am[id]=w; a+=v; q+=v*v;
        }
    } else {
        for (int i=0;i<4;i++) {
            float4 u=At(r[0][i],r[1][i],r[2][i],r[3][i],r[4][i],r[5][i]);
            for (int j=0;j<4;j++) {
                float v=float(half(u[j])); o[((size_t(b)*H+ty*4+i)*H+tx*4+j)*C+c]=half(v); a+=v; q+=v*v;
            }
        }
        if (tile==0) am[c]=0;
    }
    s1[tile*C+c]=a; s2[tile*C+c]=q;
""")

# normalise + LIF over all T, one thread per readout cell; also emits the pooled spike count
LIF_SRC = """
    uint c=thread_position_in_grid.x; int gx=thread_position_in_grid.y, k=thread_position_in_grid.z;
    int gy=k%GR, n=k/GR, q=H/GR;
    float acc[TT]; for (int t=0;t<TT;t++) acc[t]=0;
    size_t S=size_t(N)*H*H*C;
    for (int i=0;i<q;i++) for (int j=0;j<q;j++) {
        size_t id=((size_t(n)*H+gy*q+i)*H+gx*q+j)*C+c;
        float u=0;
        for (int t=0;t<TT;t++) {
            float y=float(I[(T1?0:t*S)+id])*a[t*C+c]+bb[t*C+c];
            if (RES) y+=float(mp[t*S+id]);
            if (WM) mo[t*S+id]=half(y);
            float m=y+$LAM*u, f=LV==1?(m>=$THR?1.0f:0.0f):clamp(rint(m/$THR),0.0f,float(LV));
            if (WS) s[t*S+id]=half(f);
            acc[t]+=f; u=m-$THR*f;
        }
    }
    for (int t=0;t<TT;t++) z[((size_t(t)*N*GR+k)*GR+gx)*C+c]=acc[t]/float(q*q);
    if (!WM && k==0 && gx==0) mo[c]=0;
    if (!WS && k==0 && gx==0) s[c]=0;
"""

_LIFSTEP = """
            float I_=float(I[(T1?0:t*S)+id]);
            float y=I_*a[t*C+c]+bb[t*C+c]; if (RES) y+=float(mp[t*S+id]);
            float m=y+$LAM*u, v=m-$THR; u=m-$THR*(LV==1?(v>=0?1.0f:0.0f):clamp(rint(m/$THR),0.0f,float(LV)));
            float d=gz[((size_t(t)*N*GR+n*GR+gy)*GR+gx)*C+c]*(LV==1?sur(v,$SW):((m>=0&&m<=float(LV)*$THR)?1.0f/$THR:0.0f)); if (GM) d+=float(gm[t*S+id]);
"""

# batch-norm adjoint needs sum(d) and sum(d*xhat) per (t, channel)
BMOM_SRC = """
    uint c=thread_position_in_grid.x; int n=thread_position_in_grid.y; int q=H/GR;
    size_t S=size_t(N)*H*H*C;
    float sa[TT], sb[TT]; for (int t=0;t<TT;t++) { sa[t]=0; sb[t]=0; }
    for (int i=0;i<H;i++) for (int j=0;j<H;j++) {
        int gy=i/q, gx=j/q; size_t id=((size_t(n)*H+i)*H+j)*C+c; float u=0;
        for (int t=0;t<TT;t++) {""" + _LIFSTEP + """
            sa[t]+=d; sb[t]+=d*(I_-mu[t*C+c])*r[t*C+c]; if (WD) dm[t*S+id]=half(d);
        }
    }
    if (!WD && n==0) dm[c]=0;
    for (int t=0;t<TT;t++) { A[(t*N+n)*C+c]=sa[t]; B[(t*N+n)*C+c]=sb[t]; }
"""

# delta in the Winograd domain: [36, tiles, C], routed through the max-pool argmax when POOL
DWIN_SRC = """
    uint c=thread_position_in_grid.x; int tx=thread_position_in_grid.y, k=thread_position_in_grid.z;
    int P=POOL?2:4, th=H/P, ty=k%th, n=k/th, q=H/GR;
    size_t S=size_t(N)*H*H*C, NB=T1?1:TT, NT=NB*N*th*th;
    float4 D[TT][4];
    for (int t=0;t<TT;t++) for (int i=0;i<4;i++) D[t][i]=float4(0);
    for (int i=0;i<P;i++) for (int j=0;j<P;j++) {
        int yy=ty*P+i, xx=tx*P+j, gy=yy/q, gx=xx/q;
        size_t id=((size_t(n)*H+yy)*H+xx)*C+c; float u=0;
        for (int t=0;t<TT;t++) {""" + _LIFSTEP + """
            float e=ks[t*C+c]*(d-A[t*C+c]-(I_-mu[t*C+c])*r[t*C+c]*B[t*C+c]);
            int tt=T1?0:t;
            if (POOL) { int w=am[tt*S+id]; D[tt][2*i+(w>>1)][2*j+(w&1)]+=e; } else D[tt][i][j]+=e;
        }
    }
    size_t tile=size_t(k)*th+tx;
    for (int t=0;t<int(NB);t++) {
        float e[36], f[36];
        for (int i=0;i<4;i++) Aup(D[t][i], e+i*6, 1);
        for (int j=0;j<6;j++) Aup(float4(e[j],e[6+j],e[12+j],e[18+j]), f+j, 6);
        size_t base=size_t(t)*N*th*th+tile;
        for (int g=0;g<36;g++) o[(g*NT+base)*C+c]=half(f[g]);
    }
"""

# first layer: one shared current for all steps, so delta is summed over time in pixel space
DFIRST_SRC = """
    uint c=thread_position_in_grid.x; int px=thread_position_in_grid.y, n=thread_position_in_grid.z;
    int q=H/GR, gy=(px/H)/q, gx=(px%H)/q; size_t S=size_t(N)*H*H*C, id=(size_t(n)*H*H+px)*C+c; float u=0, e=0;
    for (int t=0;t<TT;t++) {""" + _LIFSTEP + """
        e+=ks[t*C+c]*(d-A[t*C+c]-(I_-mu[t*C+c])*r[t*C+c]*B[t*C+c]);
    }
    o[id]=half(e);
"""

_mom = mx.fast.metal_kernel("mom", ["I"], ["s1", "s2"], source="""
    uint c=thread_position_in_grid.x, n=thread_position_in_grid.y; float a=0, q=0;
    for (int p=0;p<PX;p++) { float v=float(I[(size_t(n)*PX+p)*C+c]); a+=v; q+=v*v; }
    s1[n*C+c]=a; s2[n*C+c]=q;
""")

# input gradient of a Winograd convolution: [36, tiles, C] -> 6x6 patches -> summed into [B,H,H,C]
_win_adj = mx.fast.metal_kernel("win_adj", ["y"], ["o"], header=HDR, source="""
    uint c=thread_position_in_grid.x; size_t tile=thread_position_in_grid.y; float d[36];
    for (int f=0;f<36;f++) d[f]=float(y[(size_t(f)*NT+tile)*C+c]);
    for (int i=0;i<6;i++) Bf(d+i*6,1);
    for (int j=0;j<6;j++) Bf(d+j,6);
    for (int f=0;f<36;f++) o[(size_t(f)*NT+tile)*C+c]=half(d[f]);
""")
_win_gather = mx.fast.metal_kernel("win_gather", ["y"], ["o"], source="""
    uint c=thread_position_in_grid.x; int x=thread_position_in_grid.y, k=thread_position_in_grid.z;
    int Y=k%H, b=k/H, th=H/4; size_t NT=size_t(BB)*th*th;
    int ty[2]={Y/4,0}, iy[2]={Y%4+1,0}, tx[2]={x/4,0}, ix[2]={x%4+1,0}, ny=1, nx=1;
    if (Y%4==3 && Y/4+1<th) { ty[1]=Y/4+1; iy[1]=0; ny=2; } else if (Y%4==0 && Y>0) { ty[1]=Y/4-1; iy[1]=5; ny=2; }
    if (x%4==3 && x/4+1<th) { tx[1]=x/4+1; ix[1]=0; nx=2; } else if (x%4==0 && x>0) { tx[1]=x/4-1; ix[1]=5; nx=2; }
    float a=0;
    for (int p=0;p<ny;p++) for (int q=0;q<nx;q++) a+=float(y[(size_t(iy[p]*6+ix[q])*NT+(size_t(b)*th+ty[p])*th+tx[q])*C+c]);
    o[((size_t(b)*H+Y)*H+x)*C+c]=a;
""")

ONE = mx.zeros((1,), F16)
_bound = {}


def kern(name, ins, outs, src, cfg):
    """Metal templates only take ints and bools, so float constants are written into the source."""
    c = (cfg["lam"], cfg["th"], cfg["sgw"])
    if (name, c) not in _bound:
        for tok, v in zip(("$LAM", "$THR", "$SW"), c):
            src = src.replace(tok, f"{float(v)!r}f")
        tag = "_".join(f"{v:g}" for v in c).replace(".", "p").replace("-", "m")
        _bound[name, c] = mx.fast.metal_kernel(f"{name}_{tag}", ins, outs, header=HDR, source=src)
    return _bound[name, c]


_w2win = mx.fast.metal_kernel("w2win", ["w"], ["o"], header=HDR, source="""
    uint co=thread_position_in_grid.x, ci=thread_position_in_grid.y; float g[6][3], r[6];
    size_t base=size_t(co)*9*CI+ci;
    for (int j=0;j<3;j++) { Gf(w[base+j*CI], w[base+(3+j)*CI], w[base+(6+j)*CI], r); for (int i=0;i<6;i++) g[i][j]=r[i]; }
    for (int i=0;i<6;i++) { Gf(g[i][0], g[i][1], g[i][2], r); for (int j=0;j<6;j++) o[(size_t(i*6+j)*CI+ci)*CO+co]=half(r[j]); }
""")
_win2w = mx.fast.metal_kernel("win2w", ["m"], ["o"], header=HDR, source="""
    uint ci=thread_position_in_grid.x, co=thread_position_in_grid.y; float d[36], t[3][6], r[3];
    for (int f=0;f<36;f++) d[f]=float(m[(size_t(f)*CI+ci)*CO+co]);
    for (int j=0;j<6;j++) { Gt(d+j, 6, r); for (int i=0;i<3;i++) t[i][j]=r[i]; }
    for (int i=0;i<3;i++) { Gt(t[i], 1, r); for (int j=0;j<3;j++) o[(size_t(co)*9+i*3+j)*CI+ci]=r[j]; }
""")


def win_weights(w):
    """[Cout,3,3,Cin] float32 -> [36, Cin, Cout] float16"""
    co, _, _, ci = w.shape
    return _w2win(inputs=[w], template=[("CI", ci), ("CO", co)], grid=(co, ci, 1), threadgroup=(32, 8, 1),
                  output_shapes=[(36, ci, co)], output_dtypes=[F16])[0]


def win_weights_adj(Mw):
    _, ci, co = Mw.shape
    return _win2w(inputs=[Mw], template=[("CI", ci), ("CO", co)], grid=(ci, co, 1), threadgroup=(32, 8, 1),
                  output_shapes=[(co, 3, 3, ci)], output_dtypes=[F32])[0]


def tg(C, *rest):
    return (min(C, 32), *rest)


def fwd(p, sp, x, m_prev, cfg, first=False, want_m=False, want_s=True, fix=None):
    """Forward pass of one layer. x: input spikes [T*N,H,H,Cin] float16 (first layer: float image [N,32,32,3]).
    Returns a dict with the spikes "s", membrane "mo", pooled spikes "z" [T,N,grid,grid,C], batch statistics
    "st", and whatever `bwd` needs. fix: (mean, variance) to normalise with instead of this batch's (finished networks)."""
    T, C, pool, GR, res = cfg["T"], sp["c"], sp["pool"], sp["grid"], sp["res"]
    B, Hin = x.shape[0], x.shape[1]
    H = Hin // 2 if pool else Hin
    N = B if first else B // T
    th = Hin // 4
    cfn = Wh = Xh = am = None
    if first:  # real-valued pixels: ordinary convolution, once, reused at every step
        cfn = lambda w: mx.conv2d(x, w, padding=1) if not pool else M.maxpool2(mx.conv2d(x, w, padding=1)[None])[0]
        I = cfn(p["w"].astype(F16))
        s1, s2 = _mom(inputs=[I], template=[("PX", H * H), ("C", C)], grid=(C, N, 1), threadgroup=tg(C, min(N, 8), 1),
                      output_shapes=[(N, C), (N, C)], output_dtypes=[F32, F32])
        mu = s1.sum(0, keepdims=True) / (N * H * H)
        var = s2.sum(0, keepdims=True) / (N * H * H) - mu * mu
        mu, var = mx.broadcast_to(mu, (T, C)), mx.broadcast_to(var, (T, C))
    else:
        NT = B * th * th
        Xh, = _win_in(inputs=[x], template=[("H", Hin), ("C", x.shape[-1]), ("BB", B)], grid=(x.shape[-1], th, B * th),
                      threadgroup=tg(x.shape[-1], min(th, 4), 1), output_shapes=[(36, NT, x.shape[-1])], output_dtypes=[F16])
        Wh = win_weights(p["w"])
        I, am, s1, s2 = _win_out(inputs=[Xh @ Wh], template=[("H", Hin), ("C", C), ("BB", B), ("POOL", pool)], grid=(C, th, B * th),
                                 threadgroup=tg(C, min(th, 4), 1),
                                 output_shapes=[(B, H, H, C), (B, H, H, C) if pool else (C,), (NT, C), (NT, C)],
                                 output_dtypes=[F16, mx.uint8, F32, F32])
        cnt = N * H * H
        mu = s1.reshape(T, -1, C).sum(1) / cnt
        var = s2.reshape(T, -1, C).sum(1) / cnt - mu * mu
    if fix is not None:
        mu, var = (a.reshape(T, C) for a in fix)
    r = mx.rsqrt(var + 1e-5)
    a = p["g"] * r
    bb = p["b"] - mu * a
    mp = m_prev if res else ONE
    TPL = [("H", H), ("C", C), ("N", N), ("TT", T), ("GR", GR), ("RES", res), ("T1", first), ("WM", want_m), ("LV", cfg.get("levels", 1))]
    s, z, mo = kern("lif", ["I", "a", "bb", "mp"], ["s", "z", "mo"], LIF_SRC, cfg)(
        inputs=[I, a, bb, mp], template=TPL + [("WS", want_s)], grid=(C, GR, N * GR), threadgroup=tg(C, GR, 1),
        output_shapes=[(T * N, H, H, C) if want_s else (C,), (T, N, GR, GR, C), (T * N, H, H, C) if want_m else (C,)],
        output_dtypes=[F16, F32, F16])
    return dict(s=s, z=z, mo=mo if want_m else None, st=dict(mu=mu.reshape(T, 1, 1, 1, C), var=var.reshape(T, 1, 1, 1, C)),
                I=I, a=a, bb=bb, mp=mp, mu=mu, r=r, am=am, Xh=Xh, Wh=Wh, cfn=cfn, w=p["w"], TPL=TPL, first=first, pool=pool,
                dims=(T, N, H, C, GR), B=B, Hin=Hin)


def bwd(c, gz, cfg, want_gx=False, gm=None, want_gm=False):
    """Local backward pass: gz = d(local loss)/dz -> gradients of w, g, b (and of the input, when the layer is
    the hidden part of a side readout). gm = (array, scale): extra error arriving at the membrane through a shortcut
    inside the module; want_gm returns the total error at this membrane in the same form, for the shortcut below."""
    T, N, H, C, GR = c["dims"]
    I, a, bb, mp, mu, r, TPL = (c[k] for k in ("I", "a", "bb", "mp", "mu", "r", "TPL"))
    gz = gz / (H // GR) ** 2  # adjoint of the cell average
    big, TPL = mx.abs(gz).max() + 1e-30, TPL + [("GM", gm is not None)]
    if gm is not None:
        big = mx.maximum(big, mx.abs(gm[0]).max().astype(F32) * gm[1])
        gm = gm[0] * (gm[1] / big).astype(F16)
    else:
        gm = ONE
    gz = gz / big
    A, Bm, dm = kern("bmom", ["I", "a", "bb", "mp", "gz", "mu", "r", "gm"], ["A", "B", "dm"], BMOM_SRC, cfg)(
        inputs=[I, a, bb, mp, gz, mu, r, gm], template=TPL + [("WD", want_gm)], grid=(C, N, 1), threadgroup=tg(C, min(N, 8), 1),
        output_shapes=[(T * N, C), (T * N, C), (T * N, H, H, C) if want_gm else (C,)], output_dtypes=[F32, F32, F16])
    A, Bm = A.reshape(T, N, C).sum(1), Bm.reshape(T, N, C).sum(1)
    grads = dict(g=Bm.sum(0) * big, b=A.sum(0) * big)
    cnt = N * H * H
    kmax = mx.abs(a).max() + 1e-30
    scale, gx = 32 * kmax * big, None
    if c["first"]:
        d, = kern("dfirst", ["I", "a", "bb", "mp", "gz", "mu", "r", "A", "B", "ks", "gm"], ["o"], DFIRST_SRC, cfg)(
            inputs=[I, a, bb, mp, gz, mu, r, A / cnt, Bm / cnt, a / kmax / 32, gm], template=TPL, grid=(C, H * H, N),
            threadgroup=tg(C, 8, 1), output_shapes=[(N, H, H, C)], output_dtypes=[F16])
        _, (gw,) = mx.vjp(c["cfn"], (c["w"].astype(F16),), (d,))
        grads["w"] = gw.astype(F32) * scale
    else:
        tt = H // (2 if c["pool"] else 4)
        Dh, = kern("dwin", ["I", "a", "bb", "mp", "gz", "mu", "r", "A", "B", "ks", "am", "gm"], ["o"], DWIN_SRC, cfg)(
            inputs=[I, a, bb, mp, gz, mu, r, A / cnt, Bm / cnt, a / kmax / 32, c["am"], gm], template=TPL + [("POOL", c["pool"])],
            grid=(C, tt, N * tt), threadgroup=tg(C, min(tt, 4), 1), output_shapes=[(36, T * N * tt * tt, C)], output_dtypes=[F16])
        grads["w"] = win_weights_adj(c["Xh"].transpose(0, 2, 1) @ Dh) * scale
        if want_gx:
            B, Hin, ci, NT = c["B"], c["Hin"], c["Xh"].shape[-1], c["Xh"].shape[1]
            pt, = _win_adj(inputs=[Dh @ c["Wh"].transpose(0, 2, 1)], template=[("C", ci), ("NT", NT)], grid=(ci, NT, 1),
                           threadgroup=tg(ci, 8, 1), output_shapes=[(36, NT, ci)], output_dtypes=[F16])
            gx, = _win_gather(inputs=[pt], template=[("H", Hin), ("C", ci), ("BB", B)], grid=(ci, Hin, B * Hin),
                              threadgroup=tg(ci, min(Hin, 8), 1), output_shapes=[(B, Hin, Hin, ci)], output_dtypes=[F32])
            gx = gx * scale
    return grads, gx, (dm, big) if want_gm else None


def layer_step(p, sp, x, m_prev, cfg, head_loss, first=False, want_m=False):
    """One layer whose readouts are trained by autodiff: head_loss(head_params, z) -> (loss, aux)."""
    c = fwd(p, sp, x, m_prev, cfg, first, want_m)
    head = {k: v for k, v in p.items() if k not in ("w", "g", "b")}
    (loss, aux), (gh, gz) = mx.value_and_grad(head_loss, argnums=(0, 1))(head, c["z"])
    g = bwd(c, gz, cfg)[0]
    return c["s"], c["mo"], {**gh, **g}, c["st"], loss, aux


def sub(p, names):
    return {k: p[k] for k in names}


def side_fwd(p, sp, z, cfg, below=None, mo=None, st=None):
    """Forward pass of the layer's own spiking side readout on its pooled spikes z [T,N,G,G,C]. One entry per side layer.
    below: the same list from the module underneath; with side_res its (detached) side membranes are added to ours.
    mo: membrane of the main layer, the start of the shortcut path when side_skip is on."""
    out, res, skip = [], bool(cfg.get("side_res")), mo if cfg.get("side_skip") else None
    for k, (i, G, g) in enumerate(sp["side"]):
        m = below[k]["mo"] if res and below else None
        if m is not None and m.shape[1] != G:
            m = M.maxpool2(m[None])[0]
        if skip is not None:
            m = M.fit_skip(skip[None], G, sp["ac"])[0].astype(F16)
        out.append(fwd(dict(w=p["aw" + i], g=p["ag" + i], b=p["ab" + i]), dict(c=sp["ac"], pool=False, grid=g, res=m is not None),
                       z.reshape(-1, *z.shape[2:]).astype(F16), m, cfg, want_m=res or (skip is not None and k + 1 < len(sp["side"])), want_s=False,
                       fix=None if st is None else (st["amu" + i], st["avar" + i])))
        z = out[-1]["z"]
        skip = None if skip is None else out[-1]["mo"]
    return out


def hand_down(gx, dm, lower, sp, cfg):
    """The error of a module's own readout for the main layer right below, and no further: through the synapses (gx, error at the
    spikes of the lower layer) and through the membrane shortcut (dm). -> error at the lower layer's membrane, (array, scale)."""
    mo, th, T = lower["mo"], cfg["th"], cfg["T"]
    g = gx * ((mo >= 0) & (mo <= cfg["levels"] * th)).astype(F32) / th
    if sp["res"]:
        f = lambda m: M.shortcut(m.reshape(T, -1, *m.shape[1:]), sp).reshape(-1, sp["size"], sp["size"], sp["c"])
        g = g + mx.vjp(f, (mo,), (dm[0],))[1][0].astype(F32) * dm[1]
    big = mx.abs(g).max() + 1e-30
    return (g / big).astype(F16), big * cfg["reach"]


def merge(errs):
    """sum of errors given as (array, scale)"""
    if len(errs) == 1:
        return errs[0]
    e = sum(a.astype(F32) * k for a, k in errs)
    big = mx.abs(e).max() + 1e-30
    return (e / big).astype(F16), big


def module_bwd(p, sp, c, side, cfg, tgt, teacher=None, kd=0.0, prev=None, above=(), down=False):
    """Local learning of one module = one layer + its own readouts. Nothing here comes from another module except,
    if used, `teacher`: the vote of finished columns, a broadcast target like the label, and `above` (option "reach"): errors at this
    module's membrane, the first from the next module's own readout, the second (hops = 2) from the readout of the one after that, and so on.
    down: also return what the layer below may hear: this module's own error, and with hops > 1 also the errors from above that have hops left."""
    vag = mx.value_and_grad(M.side_loss, argnums=(0, 2))
    w1, w2 = cfg["l_pred"], cfg["l_aux"]
    (loss, (out, ahmu, ahvar)), (g, gs) = vag(sub(p, M.HID), M.HID, mx.stop_gradient(side[-1]["z"]), tgt, cfg, teacher, kd, None, prev)
    g, loss, gs, st = {k: v * w2 for k, v in g.items()}, loss * w2, gs * w2, dict(c["st"], ahmu=ahmu, ahvar=ahvar)
    skip, gm = bool(cfg.get("side_skip")), None
    for k in reversed(range(len(side))):
        (i, G, _), cb = sp["side"][k], side[k]
        gb, gs, gm = bwd(cb, gs.reshape(cb["z"].shape), cfg, True, gm, skip)
        if skip:  # the shortcut is linear: send the membrane error through its adjoint
            src = (side[k - 1] if k else c)["mo"]
            gm = (mx.vjp(lambda m: M.fit_skip(m[None], G, sp["ac"])[0].astype(F16), (src,), (gm[0],))[1][0], gm[1])
        g.update({"aw" + i: gb["w"], "ag" + i: gb["g"], "ab" + i: gb["b"]})
        st.update({"amu" + i: cb["st"]["mu"], "avar" + i: cb["st"]["var"]})
    gs = gs.reshape(c["z"].shape)
    if sp["lin"]:
        (l1, (_, hmu, hvar)), (g1, gz) = vag(sub(p, M.LIN), M.LIN, mx.stop_gradient(c["z"]), tgt, cfg, teacher, kd, sp["hgrid"])
        g.update({k: v * w1 for k, v in g1.items()})
        st.update(hmu=hmu, hvar=hvar)
        loss, gs = loss + w1 * l1, gs + w1 * gz
    if cfg.get("top") and above:  # textbook end-to-end backpropagation: this readout learns, but its error does not reach the main layers
        gs = mx.zeros_like(gs)
    if not above and not down:
        g.update(bwd(c, gs, cfg, gm=gm)[0])
        return g, st, loss, out, []
    hops = cfg.get("hops", 1)
    assert hops >= 99 or not cfg.get("top")
    if hops >= 99:  # no limit up to the next cut ("cuts"); without cuts this is ordinary backpropagation, used only to measure what locality costs
        both, gx, dm = bwd(c, gs, cfg, down, merge(above) if above else gm, down)
        g.update(both)
        return g, st, loss, out, [(gx, dm)] if down else []
    own, gx, dm = bwd(c, gs, cfg, down, gm, down)
    g.update(bwd(c, gs, cfg, gm=merge(above))[0] if above else own)  # errors from above change this layer's weights
    return g, st, loss, out, [(gx, dm)] + [bwd(c, mx.zeros_like(gs), cfg, True, e, True)[1:] for e in above[:hops - 1]] if down else []


def uphill(p, g, rho, norm_only=False):
    """Sharpness-aware learning inside one module: its weights, moved a small step uphill on its own loss. The learning signal is
    then measured there, which favours weights whose neighbourhood is good too. Each tensor moves in proportion to its own size
    (as in ASAM, arXiv 2102.11600), so the step does not depend on the arbitrary scale of normalised weights.
    norm_only: move only the gains and biases of the normalisations (SAM-ON, arXiv 2306.04226)."""
    gains = [k for k in p if k in ("g", "b", "ahg", "ahb") or k[:2] in ("ag", "ab")]
    ks = gains if norm_only else [k for k in p if k not in gains and k != "ahc"]
    size = {k: mx.sqrt((p[k] * p[k]).mean()) for k in ks}
    d = {k: size[k] * g[k].astype(F32) for k in ks}
    n = mx.sqrt(sum((v * v).sum() for v in d.values())) + 1e-12
    return {k: p[k] + (rho / n) * size[k] * d[k] if k in d else p[k] for k in p}


def ramp(cfg, l):
    """How much of the sharpness step module l (counted from 0) gets."""
    return l / max(1, len(cfg["arch"]) - 1) if cfg.get("rho_ramp") else 1.0


# ---------------------------------------------------------------- whole network
def head_loss_fn(sp, cfg, tgt, Y, prev=None):
    def f(h, z):
        loss, logits, hmu, hvar = M.head_loss(h, z, sp, cfg, tgt, Y, prev)
        return loss, (logits, hmu, hvar)
    return f


def forward_vote(params, stats, specs, cfg, x):
    """Vote of all side readouts of a finished network, as at inference: weighted mean log-probabilities [N,100], layer l counts sqrt(l)."""
    T, N = cfg["T"], x.shape[0]
    v, base, S, Mo, Be, W = 0, cfg, [], [], [], [math.sqrt(l + 1) for l in range(len(specs))]
    for l, (p, sp, st) in enumerate(zip(params, specs, stats)):
        j, cfg = sp["src"], M.lcfg(base, sp)
        s, m, below = (S[j], Mo[j], Be[j]) if j >= 0 else (x.astype(F16), None, None)
        if sp["res"]:
            m = M.shortcut(m.reshape(T, N, *m.shape[1:]), sp).reshape(T * N, sp["size"], sp["size"], sp["c"])
        c = fwd(p, sp, s, m, cfg, j < 0, bool(cfg.get("side_skip")) or any(b["src"] == l and b["res"] for b in specs), fix=(st["mu"], st["var"]))
        below = side_fwd(p, sp, c["z"], cfg, below, c["mo"], st)
        o = M.side_vote(M.group_heads(p, M.flat_norm(below[-1]["z"], st["ahmu"], st["ahvar"])[0], sp["a2"]).mean(1))
        v = v + (o - mx.logsumexp(o, axis=-1, keepdims=True)) * (W[l] / sum(W))
        for a, b in zip((S, Mo, Be), (c["s"], c["mo"], below)):
            a.append(b)
    return v


RISE = []


def train_grads(params, specs, cfg, spike, x, tgt, Y, kd=0.0, teacher=None):
    """Drop-in replacement for model.train_grads. teacher: optional vote (mean log-probabilities [N,100]) of columns
    that have already finished learning; used as a soft label with weight kd next to the real one."""
    T, N = cfg["T"], x.shape[0]
    side = cfg.get("aux") == "spike"
    grads, stats, losses, accs, ctx = [], [], [], [], []
    lab = tgt.argmax(-1)
    prev, base, S, Mo, inp = None, cfg, [], [], []
    for l, (p, sp) in enumerate(zip(params, specs)):
        j, cfg = sp["src"], M.lcfg(base, sp)
        s, m = (S[j], Mo[j]) if j >= 0 else (x.astype(F16), None)
        if sp["res"]:
            m = M.shortcut(m.reshape(T, N, *m.shape[1:]), sp).reshape(T * N, sp["size"], sp["size"], sp["c"])
        want_m = bool(cfg.get("side_skip")) or any(b["src"] == l and b["res"] for b in specs)
        if side:
            c = fwd(p, sp, s, m, cfg, j < 0, want_m)
            ctx.append((c, None if sp["frozen"] else side_fwd(p, sp, c["z"], cfg, ctx[j][1] if j >= 0 else None, c["mo"])))
            inp.append((s, m, j < 0))
            S.append(c["s"])
            Mo.append(c["mo"])
            continue
        s, m, g, st, loss, (logits, hmu, hvar) = layer_step(p, sp, s, m, cfg, head_loss_fn(sp, cfg, tgt, Y, prev), j < 0, want_m)
        S.append(s)
        Mo.append(m)
        prev = M.sg(logits) if prev is None else prev + M.sg(logits)
        st.update(hmu=hmu, hvar=hvar)
        grads.append(g)
        stats.append(st)
        losses.append(loss)
        accs.append((logits.mean(0).argmax(-1) == lab).mean())
    if side:
        cfg = base
        if cfg.get("l_kd") and teacher is None:  # the network's own vote on this batch, broadcast to every layer as a soft label
            v = 0
            for p, sp, (c, cb) in zip(params, specs, ctx):
                o = M.side_vote(M.group_heads(p, M.flat_norm(cb[-1]["z"])[0], sp["a2"]).mean(1))
                v = v + o - mx.logsumexp(o, axis=-1, keepdims=True)
            teacher = M.sg(v / len(specs))
        votes = []  # per layer: (number of layers up to here, sum of their log-probabilities)
        rise = RISE  # how much each module's loss went up at the uphill point (looked at by tests only)
        rise.clear()
        if cfg.get("reach"):  # each main layer also learns from the readout of the module right above it, and from nothing further up
            assert T == 1 and cfg["levels"] > 1 and not any(cfg.get(k) for k in ("l_boost", "side_skip", "side_res")) and all(sp["src"] == l - 1 for l, sp in enumerate(specs))
            soft = (teacher if cfg.get("l_kd") else None, kd, None)

            def chain(ps, ctx):
                """from the top module down; every module hands its own error one layer down"""
                above, done = [], []
                for l in reversed(range(len(specs))):
                    p, sp, (c, cb) = ps[l], specs[l], ctx[l]
                    *r, errs = module_bwd(p, sp, c, cb, cfg, tgt, *soft, above, l > 0 and l not in cfg.get("cuts", ()))
                    above = [hand_down(*e, ctx[l - 1][0], sp, cfg) for e in errs]
                    done.append(r)
                return done[::-1]
            if cfg.get("rho"):  # the point uphill is found with the module's own error only, so still nothing comes from further up
                done = [module_bwd(p, sp, c, cb, cfg, tgt, *soft)[:4] for p, sp, (c, cb) in zip(params, specs, ctx)]
                qs, up = [uphill(p, r[0], cfg["rho"] * ramp(cfg, l), bool(cfg.get("rho_on"))) for l, (p, r) in enumerate(zip(params, done))], []
                for q, sp, (si, mi, first) in zip(qs, specs, inp):
                    c2 = fwd(q, sp, si, mi, cfg, first, True)
                    up.append((c2, side_fwd(q, sp, c2["z"], cfg)))
                second = chain(qs, up)
                rise += [b[2] - a[2] for a, b in zip(done, second)]
                done = [(b[0], *a[1:]) for a, b in zip(done, second)]
            else:
                done = chain(params, ctx)
            for g, st, loss, out in done:
                grads.append(g)
                stats.append(st)
                losses.append(loss)
                accs.append((out[-1].argmax(-1) == lab).mean())
            return grads, stats, mx.stack(losses), mx.stack(accs)
        for l, (p, sp, (c, cb)) in enumerate(zip(params, specs, ctx)):
            cfg, j = M.lcfg(base, sp), sp["src"]
            if sp["frozen"]:  # finished layer: it only passes its spikes on
                votes.append((0, 0.0))
                grads.append({k: mx.zeros_like(v) for k, v in p.items()})
                stats.append(None)
                losses.append(mx.array(0.0))
                accs.append(mx.array(0.0))
                continue
            below = votes[j] if j >= 0 else (0, 0.0)
            soft = (teacher if cfg.get("l_kd") else None, kd * (cfg["l_kd"] / base["l_kd"] if cfg.get("l_kd") else 0), below if cfg.get("l_boost") and below[0] else None)
            g, st, loss, out, _ = module_bwd(p, sp, c, cb, cfg, tgt, *soft)
            if cfg.get("rho"):  # second look from a point slightly uphill, with the same input spikes: nothing leaves the module
                assert not cfg.get("side_res") and not cfg.get("side_skip")
                q, (si, mi, first) = uphill(p, g, cfg["rho"] * ramp(cfg, l), bool(cfg.get("rho_on"))), inp[l]
                c2 = fwd(q, sp, si, mi, cfg, first)
                g, _, loss2, _, _ = module_bwd(q, sp, c2, side_fwd(q, sp, c2["z"], cfg), cfg, tgt, *soft)
                rise.append(loss2 - loss)
            votes.append((below[0] + 1, below[1] + M.sg(out - mx.logsumexp(out, axis=-1, keepdims=True))))
            grads.append(g)
            stats.append(st)
            losses.append(loss)
            accs.append((out[-1].argmax(-1) == lab).mean())
    return grads, stats, mx.stack(losses), mx.stack(accs)


def check(res, T, N=64, aux="", readout="causal", depth=1, aux_rate=False, side_depth=1, side_res=False, side_skip=False, levels=1):
    """Give every implementation identical inputs at every layer and compare gradients with exact float32
    autodiff. The yardstick is ordinary half-precision autodiff: the kernels must not be less faithful.
    (Comparing free-running networks is meaningless: at random init a binary network is chaotic.)"""
    arch = [dict(c=32), dict(c=64), dict(c=96, pool=True), dict(c=96), dict(c=128, pool=True), dict(c=128, pool=True), dict(c=128)]
    cfg = dict(T=T, arch=arch, head_grid=4, res=res, proj=0 if aux == "spike" else 32, lam=0.5, th=1.0, sgw=1.0, readout=readout, aux_depth=depth, aux_rate=aux_rate, side_depth=side_depth, side_res=side_res, side_skip=side_skip, levels=levels,
               l_pred=1.0, l_con=0.3, l_sim=1.0, tau=0.1, aux=aux, aux_grid=8, aux_c=128, aux_pool=2, l_aux=1.0)
    specs, params, _ = M.build(cfg, mx.random.key(0))
    x = mx.random.normal((N, 32, 32, 3), key=mx.random.key(1))
    Y = mx.eye(100)[mx.random.randint(0, 10, (N,), key=mx.random.key(2))]
    spike = M.make_spike(1.0)
    cos = lambda a, b: float((a * b).sum() / (mx.linalg.norm(a.reshape(-1)) * mx.linalg.norm(b.reshape(-1)) + 1e-20))
    out = {}
    s, m, below = x[None], None, None
    for l, (p, sp) in enumerate(zip(params, specs)):
        def f(p, s, m):
            so, mo, mu, var = M.layer_core(p, sp, s, m, cfg, spike)
            loss, _, _, mem = M.local_loss(p, sp, so, Y, Y, cfg, None, spike, below, mo)
            return loss, (so, mo, mem)

        def auto(dt):
            M.DT = dt
            r = mx.value_and_grad(f)(p, s, m)
            mx.eval(r)
            return r
        (_, (sh, _, _)), gh = auto(mx.bfloat16)
        (_, (so, mo, mem)), g0 = auto(F32)
        flat = lambda a: a.reshape(-1, *a.shape[2:]).astype(F16)
        mp = flat(M.shortcut(m, sp)) if sp["res"] else None
        if aux == "spike":
            c = fwd(p, sp, flat(s), mp, cfg, l == 0, res or side_skip)
            under = None if below is None else [dict(mo=flat(b)) for b in below]
            g1, s1 = module_bwd(p, sp, c, side_fwd(p, sp, c["z"], cfg, under, c["mo"]), cfg, Y)[0], c["s"]
        else:
            s1, _, g1, _, _, _ = layer_step(p, sp, flat(s), mp, cfg, head_loss_fn(sp, cfg, Y, Y), first=l == 0, want_m=res)
        for nm, g, sx in (("half-precision autodiff", gh, flat(sh)), ("fast kernels", g1, s1)):
            r = out.setdefault(nm, dict(w=1.0, g=1.0, b=1.0, aw=1.0, heads=1.0, flips=0.0))
            for k in g0:
                kk = "aw" if k[:2] == "aw" else k if k in r else "heads"
                r[kk] = min(r[kk], cos(g0[k], g[k]))
            r["flips"] = max(r["flips"], float((flat(so) != sx).mean()))
        s, m, below = so, mo, mem
    return out


if __name__ == "__main__":
    for res, aux, rd, dep in ((False, "spike", "causal", 1), (True, "spike", "causal", 2), (False, "", "causal", 1), (True, "", "causal", 1), (False, "conv", "causal", 1),
                              (True, "mlp", "causal", 1), (False, "", "rate", 1), (True, "conv", "rate", 2), (False, "dense", "causal", 1), (True, "conv", "hybrid", 1)):
        for T in (1, 2, 4):
            r = check(res, T, aux=aux, readout="causal" if rd == "hybrid" else rd, depth=dep, aux_rate=rd == "hybrid", side_depth=dep)
            for nm, v in r.items():
                print(f"res={int(res)} aux={aux:4s}x{dep} {rd:6s} T={T} {nm:24s}", {k: round(a, 4) for k, a in v.items()})
            h, f = r["half-precision autodiff"], r["fast kernels"]
            assert all(1 - f[k] <= 1.1 * (1 - h[k]) + 1e-3 for k in ("w", "g", "b", "aw", "heads")) and f["flips"] <= 1.1 * h["flips"] + 1e-4
    print("FAST KERNELS ARE AT LEAST AS FAITHFUL AS HALF-PRECISION AUTODIFF")
