import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from datetime import datetime
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.metrics import r2_score, mean_absolute_error
from lightgbm import LGBMRegressor
SEED=42
def pd_(x):
    if pd.isna(x): return pd.NaT
    s=str(x).strip()
    for f in ("%Y-%m-%d","%d/%m/%Y","%m/%d/%Y","%d-%b-%y"):
        try: return pd.Timestamp(datetime.strptime(s,f))
        except: pass
    return pd.to_datetime(s,errors="coerce",dayfirst=True)
def oof(k_tr,y,k_te,sm=5):
    gm=y.mean(); k_tr=k_tr.reset_index(drop=True); y=pd.Series(y).reset_index(drop=True)
    o=np.full(len(k_tr),gm); kf=KFold(5,shuffle=True,random_state=SEED)
    for a,b in kf.split(k_tr):
        g=pd.DataFrame({"k":k_tr.iloc[a],"y":y.iloc[a]}).groupby("k")["y"];m,c=g.mean(),g.count()
        s=(m*c+gm*sm)/(c+sm); o[b]=k_tr.iloc[b].map(s).fillna(gm).values
    g=pd.DataFrame({"k":k_tr,"y":y}).groupby("k")["y"];m,c=g.mean(),g.count();s=(m*c+gm*sm)/(c+sm)
    return o,k_te.map(s).fillna(gm).values
def san(M):
    M=np.asarray(M,float);M[~np.isfinite(M)]=np.nan;cm=np.nanmedian(M,0)
    i=np.where(np.isnan(M));M[i]=np.take(cm,i[1]);return np.nan_to_num(M)
def lg(): return LGBMRegressor(n_estimators=600,num_leaves=63,learning_rate=0.03,subsample=0.8,colsample_bytree=0.8,min_child_samples=30,n_jobs=-1,random_state=SEED,verbose=-1)
df=pd.read_csv("rent_transactions_enriched.csv",low_memory=False)
df["price"]=pd.to_numeric(df["Transaction Price"],errors="coerce")
df=df[df["price"].notna()&(df["price"]>0)]
lo,hi=df["price"].quantile([.005,.995]);df=df[(df["price"]>=lo)&(df["price"]<=hi)]
df["fa"]=pd.to_numeric(df["floorArea"],errors="coerce")
df=df[df["fa"].notna()&(df["fa"]>0)].copy()           # real area
df["_d"]=df["Transaction Date"].apply(pd_)
df=df[df["_d"].notna()&(df["_d"]>="2018-01-01")].copy() # real date too -> identical set
df["y"]=np.log1p(df["price"]);df["bd"]=pd.to_numeric(df["bedrooms"],errors="coerce").fillna(2)
df["ba"]=pd.to_numeric(df["bathrooms"],errors="coerce").fillna(1)
df["apb"]=df["fa"]/(df["bd"]+1);df["rta"]=(df["bd"]+df["ba"])/(df["fa"]+1);df["a2"]=df["fa"]**2
df["yr"]=df["_d"].dt.year;df["mo"]=df["_d"].dt.month
df["msin"]=np.sin(2*np.pi*df["mo"]/12);df["mcos"]=np.cos(2*np.pi*df["mo"]/12)
for c in ["Property Type","region","tenure"]:df[c+"_e"]=df[c].astype("category").cat.codes
df=df.sort_values("_d").reset_index(drop=True)
BASE=["fa","bd","ba","apb","rta","a2","yr","msin","mcos","Property Type_e","region_e","tenure_e"]
def feats(tr,te):
    tr,te=tr.copy(),te.copy()
    for k in ["district","Postal Code","Project Name"]:
        o,t=oof(tr[k].astype(str),tr["y"].values,te[k].astype(str));tr[k]=o;te[k]=t
    F=BASE+["district","Postal Code","Project Name"]
    return san(tr[F].values),san(te[F].values),tr["y"].values,te["y"].values
N=len(df);print("identical modelling set N =",N)
# temporal hold-out
sp=int(N*.8);Xa,Xb,ya,yb=feats(df.iloc[:sp],df.iloc[sp:]);m=lg();m.fit(Xa,ya);p=m.predict(Xb)
print("TEMPORAL hold-out  R2=%.4f  MAE=$%.0f"%(r2_score(yb,p),mean_absolute_error(np.expm1(yb),np.expm1(p))))
# random 5-fold
kf=KFold(5,shuffle=True,random_state=SEED);r=[]
for a,b in kf.split(df):
    Xa,Xb,ya,yb=feats(df.iloc[a],df.iloc[b]);m=lg();m.fit(Xa,ya);r.append(r2_score(yb,m.predict(Xb)))
print("RANDOM 5-fold CV   R2=%.4f ± %.4f"%(np.mean(r),np.std(r)))
