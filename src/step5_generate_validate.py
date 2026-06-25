"""
=============================================================================
STEP 5 v3 — Generate and Validate (PCA-Space Generator)
=============================================================================
Works with Step 4 v3's PCA-space FC architecture.
Generates PCA scores, reconstructs to full spectra, validates.
=============================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats as sp_stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path("data/preprocessed")
MODEL_PATH = Path("models/wgan_gp/checkpoint_final.pt")
PCA_MODEL_PATH = Path("models/wgan_gp/pca_model.npz")
CONDITION_PROP = "OC"
N_SYNTHETIC_PER_TAIL = 50; N_TAIL_POINTS = 15; N_FULL = 200
MMD_N_BOOT = 100; KS_ALPHA = 0.05
ABSORPTION_BANDS = {480:"Fe-oxide",670:"Chlorophyll",930:"O-H stretch",1000:"Goethite",1200:"O-H bend",1400:"O-H/H2O"}
FILTER_STD = 3.0; FILTER_CORR = 0.5
OUT_DIR = Path("figures/step5"); OUT_DIR.mkdir(parents=True, exist_ok=True)
AUG_DIR = Path("data/augmented"); AUG_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DPI = 300; SEED = 42

class SpectralPCATransform:
    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=True); obj = cls.__new__(cls)
        obj.n_components = int(d["n_components"]); obj.standardise = bool(d["standardise"])
        obj.pca = PCA(n_components=obj.n_components)
        obj.pca.components_=d["components"]; obj.pca.mean_=d["mean"]
        obj.pca.explained_variance_=d["explained_variance"]
        obj.pca.explained_variance_ratio_=d["explained_variance_ratio"]
        obj.pca.n_components_=obj.n_components; obj.pca.n_features_in_=len(d["mean"])
        if obj.standardise and d["scaler_mean"] is not None:
            obj.scaler=StandardScaler(); obj.scaler.mean_=d["scaler_mean"]
            obj.scaler.scale_=d["scaler_scale"]; obj.scaler.var_=d["scaler_scale"]**2
            obj.scaler.n_features_in_=len(d["scaler_mean"]); obj.scaler.n_samples_seen_=297
        else: obj.scaler=None
        obj.fitted=True; return obj
    def inverse_transform(self, scores):
        X=self.pca.inverse_transform(scores)
        if self.standardise and self.scaler: X=self.scaler.inverse_transform(X)
        return X

class Generator(nn.Module):
    def __init__(self, latent_dim, cond_embed_dim, output_dim, hidden_dims):
        super().__init__(); self.latent_dim=latent_dim; self.output_dim=output_dim
        self.cond_embed=nn.Sequential(nn.Linear(1,cond_embed_dim),nn.LeakyReLU(0.2))
        layers=[]; in_dim=latent_dim+cond_embed_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim,h),nn.BatchNorm1d(h),nn.LeakyReLU(0.2)]); in_dim=h
        layers.append(nn.Linear(in_dim,output_dim)); self.network=nn.Sequential(*layers)
    def forward(self,z,c): return self.network(torch.cat([z,self.cond_embed(c)],dim=1))

def load_gen_pca(mp, pp):
    ck=torch.load(mp,map_location=DEVICE,weights_only=False); cfg=ck["config"]
    n_pca=ck.get("n_pca_components",cfg.get("n_pca_components",30))
    g=Generator(cfg["latent_dim"],cfg["cond_embed_dim"],n_pca,cfg["gen_hidden"]).to(DEVICE)
    g.load_state_dict(ck["generator_state"]); g.eval()
    meta={"epoch":ck["epoch"],"cond_min":ck["cond_min"],"cond_max":ck["cond_max"],
          "cond_range":ck["cond_range"],"latent_dim":cfg["latent_dim"],"n_pca":n_pca}
    pca_t=SpectralPCATransform.load(pp)
    print(f"  Gen epoch {meta['epoch']}, PCA {n_pca}d -> {pca_t.pca.n_features_in_}wl")
    return g, meta, pca_t

def gen_spectra(g, meta, pca_t, cvals, n_per):
    all_s,all_c=[],[]
    with torch.no_grad():
        for cv in cvals:
            cn=np.clip((cv-meta["cond_min"])/meta["cond_range"],0,1)
            ct=torch.FloatTensor([[cn]]*n_per).to(DEVICE)
            z=torch.randn(n_per,meta["latent_dim"],device=DEVICE)
            fp=g(z,ct).cpu().numpy(); fs=pca_t.inverse_transform(fp)
            all_s.append(fs); all_c.extend([cv]*n_per)
    return np.vstack(all_s),np.array(all_c)

def gen_tails(g,meta,pca_t,Y,np_,nper):
    y=Y[CONDITION_PROP].values; p10,p90=np.percentile(y,[10,90])
    sl,cl=gen_spectra(g,meta,pca_t,np.linspace(meta["cond_min"],p10,np_),nper)
    sh,ch=gen_spectra(g,meta,pca_t,np.linspace(p90,meta["cond_max"],np_),nper)
    print(f"  Tails: {len(cl)} low + {len(ch)} high"); return np.vstack([sl,sh]),np.concatenate([cl,ch]),p10,p90

def filt(real,synth,conds):
    r=real.values if hasattr(real,"values") else real; n0=len(synth)
    rmin,rmax=r.min(0),r.max(0); mg=(rmax-rmin)*0.1
    synth=np.clip(synth,rmin-mg,rmax+mg); rm=r.mean(0); ms=np.median(r.std(1))
    keep=np.ones(len(synth),bool)
    for i in range(len(synth)):
        cr=np.corrcoef(rm,synth[i])[0,1]
        if np.isnan(cr) or cr<FILTER_CORR: keep[i]=False
        elif synth[i].std()>ms*FILTER_STD: keep[i]=False
    print(f"  Filter: {n0}->{keep.sum()} (rm {n0-keep.sum()})"); return synth[keep],conds[keep]

def mmd_rbf(X,Y,g=None):
    X,Y=torch.FloatTensor(X),torch.FloatTensor(Y)
    if g is None: d=torch.cdist(X,X); g=1.0/(2*torch.median(d[d>0])**2+1e-8)
    rbf=lambda A,B:torch.exp(-g*torch.cdist(A,B)**2)
    return (rbf(X,X).mean()+rbf(Y,Y).mean()-2*rbf(X,Y).mean()).item()

def mmd_boot(real,synth,nb=100):
    r=real.values if hasattr(real,"values") else real; mo=mmd_rbf(r,synth)
    bs=[mmd_rbf(r[np.random.choice(len(r),len(r),True)],synth[np.random.choice(len(synth),len(synth),True)]) for _ in range(nb)]
    nl=[mmd_rbf(r[idx:=np.random.choice(len(r),len(r)//2,False)],r[np.setdiff1d(range(len(r)),idx)]) for _ in range(nb)]
    return {"mmd":mo,"ci_95_low":np.percentile(bs,2.5),"ci_95_high":np.percentile(bs,97.5),"null_mean":np.mean(nl),"null_std":np.std(nl),"p_value":(np.array(nl)>=mo).mean()}

def ks_test(real,synth,wl,alpha):
    r=real.values if hasattr(real,"values") else real
    res=np.array([sp_stats.ks_2samp(r[:,j],synth[:,j]) for j in range(r.shape[1])])
    s,p=res[:,0],res[:,1]; n=(p<alpha).sum(); return s,p,n,100*n/len(wl)

def plot_overlay(real,synth,wl,od):
    r=real.values if hasattr(real,"values") else real
    fig,axes=plt.subplots(2,1,figsize=(14,9),sharex=True,gridspec_kw={"height_ratios":[3,1]})
    rm,rs,sm,ss=r.mean(0),r.std(0),synth.mean(0),synth.std(0)
    axes[0].fill_between(wl,rm-2*rs,rm+2*rs,color="#8D6E63",alpha=0.15,label="Real +/-2std")
    axes[0].plot(wl,rm,color="#3E2723",linewidth=2,label=f"Real (n={len(r)})")
    axes[0].fill_between(wl,sm-2*ss,sm+2*ss,color="#C62828",alpha=0.10,label="Synth +/-2std")
    axes[0].plot(wl,sm,color="#C62828",linewidth=2,linestyle="--",label=f"Synth (n={len(synth)})")
    axes[0].legend(fontsize=9); axes[0].set_title("Real vs synthetic",fontweight="bold")
    axes[0].set_ylabel("Spectral value")
    axes[1].fill_between(wl,0,sm-rm,where=(sm-rm)>=0,color="#C62828",alpha=0.3)
    axes[1].fill_between(wl,0,sm-rm,where=(sm-rm)<0,color="#1565C0",alpha=0.3)
    axes[1].axhline(0,color="#BDBDBD",linewidth=0.5)
    axes[1].set_xlabel("Wavelength (nm)"); axes[1].set_ylabel("Diff"); axes[-1].set_xlim(wl[0],wl[-1])
    plt.tight_layout(); fig.savefig(od/"spectral_overlay.png",dpi=DPI,bbox_inches="tight"); plt.show()

def plot_pca(real,synth,Y_r,sc,prop,od):
    r=real.values if hasattr(real,"values") else real; c=np.vstack([r,synth])
    cs=StandardScaler().fit_transform(c); pca=PCA(3); s=pca.fit_transform(cs); v=pca.explained_variance_ratio_*100; nr=len(r)
    fig,axes=plt.subplots(1,3,figsize=(18,5.5))
    axes[0].scatter(s[:nr,0],s[:nr,1],s=16,alpha=0.4,color="#6D4C41",label=f"Real({nr})")
    axes[0].scatter(s[nr:,0],s[nr:,1],s=16,alpha=0.4,color="#C62828",label=f"Synth({len(synth)})")
    axes[0].set_xlabel(f"PC1({v[0]:.1f}%)"); axes[0].set_ylabel(f"PC2({v[1]:.1f}%)"); axes[0].legend(fontsize=9)
    ac=np.concatenate([Y_r[prop].values,sc]); im=axes[1].scatter(s[:,0],s[:,1],c=ac,cmap="YlOrBr_r",s=16,alpha=0.5)
    plt.colorbar(im,ax=axes[1],label=prop); axes[1].set_title(f"By {prop}")
    axes[2].scatter(s[:nr,0],s[:nr,2],s=16,alpha=0.4,color="#6D4C41"); axes[2].scatter(s[nr:,0],s[nr:,2],s=16,alpha=0.4,color="#C62828")
    axes[2].set_xlabel(f"PC1({v[0]:.1f}%)"); axes[2].set_ylabel(f"PC3({v[2]:.1f}%)")
    plt.suptitle("PCA: real vs synthetic",fontsize=14,fontweight="bold"); plt.tight_layout()
    fig.savefig(od/"pca_real_vs_synthetic.png",dpi=DPI,bbox_inches="tight"); plt.show()

def plot_ks(ks_s,ks_p,wl,alpha,od):
    fig,axes=plt.subplots(2,1,figsize=(14,7),sharex=True)
    axes[0].plot(wl,ks_s,color="#3E2723"); axes[0].fill_between(wl,0,ks_s,color="#8D6E63",alpha=0.3)
    sig=ks_p<alpha; axes[1].scatter(wl[~sig],-np.log10(ks_p[~sig]),s=8,color="#6D4C41",alpha=0.5)
    axes[1].scatter(wl[sig],-np.log10(ks_p[sig]),s=12,color="#C62828",alpha=0.7)
    axes[1].axhline(-np.log10(alpha),color="#C62828",linestyle="--")
    axes[-1].set_xlim(wl[0],wl[-1]); axes[1].set_xlabel("Wavelength (nm)")
    n=sig.sum(); axes[0].text(0.98,0.92,f"Rejected:{n}/{len(wl)}({100*n/len(wl):.1f}%)",transform=axes[0].transAxes,fontsize=9,ha="right",va="top",fontfamily="monospace",bbox=dict(fc="white",alpha=0.9))
    plt.tight_layout(); fig.savefig(od/"ks_tests.png",dpi=DPI,bbox_inches="tight"); plt.show()

def check_abs(real,synth,wl,bands,od):
    r=real.values if hasattr(real,"values") else real
    act={w:n for w,n in bands.items() if wl[0]<=w<=wl[-1]}
    if not act: return None
    res=[]; fig,axes=plt.subplots(1,len(act),figsize=(4.5*len(act),4.5))
    if len(act)==1: axes=[axes]
    for i,(w,nm) in enumerate(act.items()):
        ax=axes[i]; m=(wl>=w-30)&(wl<=w+30); ws=wl[m]
        rm,sm=r[:,m].mean(0),synth[:,m].mean(0); rs,ss=r[:,m].std(0),synth[:,m].std(0)
        ax.fill_between(ws,rm-rs,rm+rs,color="#8D6E63",alpha=0.2); ax.plot(ws,rm,color="#3E2723",linewidth=2)
        ax.fill_between(ws,sm-ss,sm+ss,color="#C62828",alpha=0.15); ax.plot(ws,sm,color="#C62828",linewidth=2,linestyle="--")
        cr=np.corrcoef(rm,sm)[0,1]; mae=np.abs(rm-sm).mean()
        ax.set_title(f"{nm}({w}nm)\nr={cr:.3f}",fontsize=10,fontweight="bold")
        res.append({"band":nm,"wavelength_nm":w,"correlation_r":round(cr,4),"mean_MAE":round(mae,4)})
    plt.suptitle("Absorption band fidelity",fontweight="bold"); plt.tight_layout()
    fig.savefig(od/"absorption_band_fidelity.png",dpi=DPI,bbox_inches="tight"); plt.show()
    return pd.DataFrame(res)

def check_cond(real,Y_r,synth,sc,prop,od):
    r=real.values if hasattr(real,"values") else real; c=np.vstack([r,synth])
    cs=StandardScaler().fit_transform(c); pca=PCA(2); s=pca.fit_transform(cs); nr=len(r); rc=Y_r[prop].values
    _,_,rr,_,_=sp_stats.linregress(rc,s[:nr,0]); _,_,rs,_,_=sp_stats.linregress(sc,s[nr:,0])
    fig,axes=plt.subplots(1,2,figsize=(14,5.5))
    axes[0].scatter(rc,s[:nr,0],s=18,alpha=0.5,color="#6D4C41"); axes[0].scatter(sc,s[nr:,0],s=18,alpha=0.5,color="#C62828")
    s1,i1,_,_,_=sp_stats.linregress(rc,s[:nr,0]); s2,i2,_,_,_=sp_stats.linregress(sc,s[nr:,0])
    x=np.linspace(min(rc.min(),sc.min()),max(rc.max(),sc.max()),100)
    axes[0].plot(x,s1*x+i1,color="#3E2723",label=f"Real(r={rr:.3f})"); axes[0].plot(x,s2*x+i2,color="#C62828",linestyle="--",label=f"Synth(r={rs:.3f})")
    axes[0].legend(fontsize=8); axes[0].set_xlabel(prop); axes[0].set_title("Trend preservation")
    bins=np.linspace(min(rc.min(),sc.min()),max(rc.max(),sc.max()),30)
    axes[1].hist(rc,bins=bins,alpha=0.6,color="#6D4C41",density=True); axes[1].hist(sc,bins=bins,alpha=0.5,color="#C62828",density=True)
    axes[1].set_xlabel(prop); axes[1].set_title(f"{prop} distribution")
    plt.suptitle("Condition fidelity",fontweight="bold"); plt.tight_layout()
    fig.savefig(od/"condition_fidelity.png",dpi=DPI,bbox_inches="tight"); plt.show()
    return {"real_pc1_corr":round(rr,4),"synth_pc1_corr":round(rs,4),"trend_preserved":abs(rr-rs)<0.15}

def build_aug(X_tr,Y_tr,synth,conds,prop,ad):
    Ys=pd.DataFrame(np.full((len(conds),Y_tr.shape[1]),np.nan),columns=Y_tr.columns); Ys[prop]=conds
    Xs=pd.DataFrame(synth,columns=X_tr.columns)
    Xr=X_tr.copy(); Xr.insert(0,"_source","real"); Xs.insert(0,"_source","synthetic")
    Yr=Y_tr.copy(); Yr.insert(0,"_source","real"); Ys.insert(0,"_source","synthetic")
    pd.concat([Xr,Xs],ignore_index=True).to_csv(ad/"X_train_augmented.csv",index=False)
    pd.concat([Yr,Ys],ignore_index=True).to_csv(ad/"Y_train_augmented.csv",index=False)
    Xs.drop(columns=["_source"]).to_csv(ad/"X_synthetic.csv",index=False)
    pd.DataFrame({prop:conds}).to_csv(ad/"Y_synthetic.csv",index=False)
    print(f"  Aug: {len(X_tr)} real + {len(synth)} synth = {len(X_tr)+len(synth)}")

def main():
    print("="*70); print("  STEP 5 v3 — PCA-Space Validation"); print("="*70)
    torch.manual_seed(SEED); np.random.seed(SEED)
    X_tr=pd.read_csv(DATA_DIR/"X_train.csv",index_col=0); Y_tr=pd.read_csv(DATA_DIR/"Y_train.csv",index_col=0)
    wl=np.load(DATA_DIR/"wavelengths_preprocessed.npy"); print(f"  Train:{X_tr.shape}")
    g,meta,pca_t=load_gen_pca(MODEL_PATH,PCA_MODEL_PATH)
    print("\nGenerating..."); st,ct,p10,p90=gen_tails(g,meta,pca_t,Y_tr,N_TAIL_POINTS,N_SYNTHETIC_PER_TAIL)
    sf,cf=gen_spectra(g,meta,pca_t,np.linspace(meta["cond_min"],meta["cond_max"],N_FULL),1)
    print("\nFiltering..."); stf,ctf=filt(X_tr,st,ct); sff,cff=filt(X_tr,sf,cf)
    print("\nValidating..."); plot_overlay(X_tr,sff,wl,OUT_DIR); plot_pca(X_tr,sff,Y_tr,cff,CONDITION_PROP,OUT_DIR)
    mr=mmd_boot(X_tr,sff,MMD_N_BOOT); print(f"  MMD={mr['mmd']:.6f} p={mr['p_value']:.4f}")
    ks_s,ks_p,kn,kp=ks_test(X_tr,sff,wl,KS_ALPHA); plot_ks(ks_s,ks_p,wl,KS_ALPHA,OUT_DIR); print(f"  KS:{kp:.1f}%")
    br=check_abs(X_tr,sff,wl,ABSORPTION_BANDS,OUT_DIR); cr=check_cond(X_tr,Y_tr,sff,cff,CONDITION_PROP,OUT_DIR)
    print("\nBuilding augmented..."); build_aug(X_tr,Y_tr,stf,ctf,CONDITION_PROP,AUG_DIR)
    m={"mmd":mr["mmd"],"mmd_ci_low":mr["ci_95_low"],"mmd_ci_high":mr["ci_95_high"],"mmd_p_value":mr["p_value"],"ks_rejected_pct":kp,"ks_rejected_n":kn,"cond_fidelity_real_r":cr["real_pc1_corr"],"cond_fidelity_synth_r":cr["synth_pc1_corr"],"cond_trend_preserved":cr["trend_preserved"],"n_real_train":len(X_tr),"n_synthetic_tail":len(stf),"n_synthetic_validation":len(sff)}
    pd.DataFrame([m]).to_csv(OUT_DIR/"validation_metrics.csv",index=False)
    if br is not None: br.to_csv(OUT_DIR/"absorption_band_results.csv",index=False)
    print(f"\n{'='*70}\n  DONE — MMD={mr['mmd']:.6f} KS={kp:.1f}% Cond r={cr['synth_pc1_corr']:.3f}\n{'='*70}")

if __name__=="__main__": main()
