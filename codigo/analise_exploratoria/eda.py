"""EDA, diagnóstico e tabelas para a prescrição. Uso: python codigo/analise_exploratoria/eda.py"""
import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
RAIZ = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(RAIZ/"codigo/transformacao"))
from causas import classificar, GRUPOS
OUT = RAIZ/"resultados"; FIG = OUT/"figuras"; FIG.mkdir(parents=True, exist_ok=True)
b = pd.read_csv(RAIZ/"dados/base_final/base_municipal.csv", dtype={"codmun6":str,"codmun7":str})
EVIT = list(GRUPOS); Y = "taxa_evitaveis_padronizada"
REG = ["Norte","Nordeste","Sudeste","Sul","Centro-Oeste"]; QS = sorted(b.quinto_renda.unique())
AZUL, CINZA = "#2563a8", "#8a8f98"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":150,"savefig.bbox":"tight"})
def salvar(nome): plt.savefig(FIG/f"{nome}.png"); plt.close()
def tab(df, nome): df.to_csv(OUT/f"{nome}.csv", float_format="%.4f"); print(f"\n== {nome}\n{df.round(3).to_string()}")

# ---------- taxas agregadas (padronização direta com óbitos somados)
sim = pd.concat([pd.read_csv(f, dtype={"codmun6":str,"causa":str}) for f in sorted(glob.glob(str(RAIZ/"dados/fontes_originais/sim_municipio_*.csv.gz")))])
sim["grupo"] = sim.causa.map({c:classificar(c) for c in sim.causa.unique()}); sim = sim[sim.codmun6.isin(b.codmun6)]
pop = pd.read_csv(RAIZ/"dados/fontes_originais/ibge_populacao_idade.csv.gz", dtype=str)
pop["codmun6"] = pop["Município (Código)"].str[:6]; pop["faixa"] = pop.Idade.str.replace(r"(\d+) a (\d+) anos", r"\1-\2", regex=True)
pop["n"] = pop.Valor.astype(float); pp = pop.pivot(index="codmun6", columns="faixa", values="n")
peso = pp.sum()/pp.sum().sum()
ob = sim[sim.grupo.isin(EVIT)].groupby(["codmun6","grupo","faixa"]).obitos.sum()
def agregada(chaves):
    """chaves: colunas da base municipal. Retorna taxa anual padronizada por 100 mil, total e por subgrupo."""
    m = b.set_index("codmun6")[chaves]
    d = ob.reset_index().join(m, on="codmun6")
    den = pp.join(m).groupby(chaves)[list(pp.columns)].sum()
    res = {}
    for g in ["total"]+EVIT:
        x = d if g=="total" else d[d.grupo==g]
        num = x.pivot_table(index=chaves, columns="faixa", values="obitos", aggfunc="sum").reindex(index=den.index, columns=den.columns).fillna(0)
        res[g] = 1e5*((num/(3*den))*peso).sum(axis=1)
    return pd.DataFrame(res)
b["_br"] = "Brasil"; br = agregada(["_br"])
tab(br, "taxa_brasil"); tq = agregada(["quinto_renda"]); tab(tq, "taxa_por_quinto")
tr = agregada(["regiao"]).reindex(REG); tab(tr, "taxa_por_regiao")
trq = agregada(["regiao","quinto_renda"]).total.unstack().reindex(REG); tab(trq, "taxa_regiao_quinto")
nq = b.pivot_table(index="regiao", columns="quinto_renda", values="codmun6", aggfunc="count").reindex(REG).fillna(0); tab(nq,"n_regiao_quinto")
tu = agregada(["uf"]); tab(tu.sort_values("total"), "taxa_por_uf")
tab(b.groupby("quinto_renda").agg(municipios=("codmun6","size"), populacao_5_74=("populacao_5_74","sum"), renda_min=("renda_media_pc","min"), renda_max=("renda_media_pc","max"), mal_def_mediana=("pct_mal_definidas","median")), "perfil_quintos")

# ---------- estatística descritiva
V = {Y:"Mortalidade evitável padronizada (por 100 mil/ano)", "renda_media_pc":"Renda domiciliar per capita média (R$)", "alfabetizacao_pct":"Alfabetização 15+ (%)",
     "esgoto_adequado_pct":"Esgoto adequado (% domicílios)", "pib_per_capita":"PIB per capita (R$)", "idhm_2010":"IDHM 2010", "pct_mal_definidas":"Causas mal definidas (%)", "populacao_5_74":"População 5-74 anos"}
V.update({f"taxa_{g}_padronizada":f"Taxa {g} (por 100 mil/ano)" for g in EVIT})
d = b[list(V)].describe().T.rename(columns={"count":"n","mean":"media","std":"desvio_padrao","min":"minimo","25%":"q1","50%":"mediana","75%":"q3","max":"maximo"})
d["assimetria"] = b[list(V)].skew(); tab(d, "estatisticas_descritivas")

# ---------- figuras de distribuição
P = [Y,"renda_media_pc","alfabetizacao_pct","esgoto_adequado_pct","pib_per_capita","pct_mal_definidas"]
for nome, tipo in [("fig01_histogramas","h"),("fig02_boxplots","b")]:
    fig, ax = plt.subplots(2,3,figsize=(12,6.5))
    for a,c in zip(ax.flat,P):
        if tipo=="h":
            a.hist(b[c].dropna(), bins=40, color=AZUL); a.axvline(b[c].mean(),color="black",lw=1,label="média"); a.axvline(b[c].median(),color="black",lw=1,ls="--",label="mediana"); a.set_ylabel("municípios")
        else: a.boxplot(b[c].dropna(), orientation="horizontal", flierprops={"markersize":2}); a.set_yticks([])
        a.set_title(V[c], fontsize=9)
    if tipo=="h": ax.flat[0].legend(frameon=False)
    plt.tight_layout(); salvar(nome)
for nome, col, ordem in [("fig03_box_quinto","quinto_renda",QS),("fig04_box_regiao","regiao",REG)]:
    plt.figure(figsize=(9,4)); plt.boxplot([b.loc[b[col]==k,Y] for k in ordem], tick_labels=ordem, flierprops={"markersize":2})
    plt.ylabel("óbitos evitáveis por 100 mil/ano"); plt.title("Distribuição municipal da mortalidade evitável (taxa padronizada, 2022-2024)"); salvar(nome)
fig, ax = plt.subplots(2,2,figsize=(11,8))
for a,c in zip(ax.flat,["renda_media_pc","alfabetizacao_pct","esgoto_adequado_pct","pib_per_capita"]):
    a.scatter(b[c], b[Y], s=3, alpha=.25, color=AZUL); a.set_xlabel(V[c]); a.set_ylabel("taxa por 100 mil/ano")
    if c in ("renda_media_pc","pib_per_capita"): a.set_xscale("log")
    g = b.groupby(pd.qcut(b[c].rank(method="first"),20), observed=True)[[c,Y]].median(); a.plot(g[c],g[Y],color="black",lw=2,label="mediana em 20 faixas"); a.legend(frameon=False)
plt.tight_layout(); salvar("fig05_dispersao")

# ---------- anomalias
q1,q3 = b[Y].quantile([.25,.75]); lim = (q1-1.5*(q3-q1), q3+1.5*(q3-q1))
out = b[(b[Y]<lim[0])|(b[Y]>lim[1])]
an = {"limite_inferior":lim[0],"limite_superior":lim[1],"n_acima":int((b[Y]>lim[1]).sum()),"n_abaixo":int((b[Y]<lim[0]).sum()),"mediana_pop_outliers":float(out.populacao_5_74.median()),"mediana_pop_geral":float(b.populacao_5_74.median())}
tab(out.sort_values(Y,ascending=False)[["municipio","uf","populacao_5_74",Y,"pct_mal_definidas"]], "anomalias")
tab(b.groupby("porte").agg(n=("codmun6","size"), media=(Y,"mean"), mediana=(Y,"median"), desvio=(Y,"std"), minimo=(Y,"min"), maximo=(Y,"max")), "dispersao_por_porte")
plt.figure(figsize=(9,4)); plt.scatter(b.populacao_5_74,b[Y],s=3,alpha=.3,color=AZUL); plt.xscale("log"); plt.axhline(br.total.iloc[0],color="black",lw=1,label="Brasil"); plt.xlabel("população de 5 a 74 anos (escala log)"); plt.ylabel("taxa por 100 mil/ano"); plt.title("Municípios pequenos oscilam mais"); plt.legend(frameon=False); salvar("fig06_funil")

# ---------- correlações
C = [Y,"renda_media_pc","alfabetizacao_pct","esgoto_adequado_pct","pib_per_capita","idhm_2010","pct_mal_definidas"]
for met in ["pearson","spearman"]: tab(b[C].corr(method=met), f"correlacao_{met}")
M = b[C].corr(method="spearman")
plt.figure(figsize=(7.5,6)); plt.imshow(M,cmap="RdBu_r",vmin=-1,vmax=1); rot=["Mort. evitável","Renda","Alfabetização","Esgoto","PIB pc","IDHM 2010","Mal definidas"]
plt.xticks(range(7),rot,rotation=40,ha="right"); plt.yticks(range(7),rot)
for i in range(7):
    for j in range(7): plt.text(j,i,f"{M.iloc[i,j]:.2f}",ha="center",va="center",fontsize=8,color="white" if abs(M.iloc[i,j])>.6 else "black")
plt.colorbar(); plt.title("Correlação de Spearman entre municípios"); salvar("fig07_correlacao")
X4 = ["renda_media_pc","alfabetizacao_pct","esgoto_adequado_pct","pib_per_capita"]
tab(pd.DataFrame({r:{c: g[c].corr(g[Y],method="spearman") for c in X4} for r,g in b.groupby("regiao")}).T.reindex(REG), "spearman_por_regiao")
alvos = [Y]+[f"taxa_{g}_padronizada" for g in ["externas","nao_transmissiveis","infecciosas","maternas"]]+["taxa_evitaveis_corrigida_mal_def"]
tab(pd.DataFrame({a:{c:b[c].corr(b[a],method="spearman") for c in X4} for a in alvos}).T, "spearman_por_causa")
def wcorr(x,y,w):
    mx,my=np.average(x,weights=w),np.average(y,weights=w); return np.average((x-mx)*(y-my),weights=w)/np.sqrt(np.average((x-mx)**2,weights=w)*np.average((y-my)**2,weights=w))
tab(pd.DataFrame({"todos":{c:b[c].corr(b[Y],method="spearman") for c in X4},
  "sem_ate_5mil":{c:b[b.populacao_5_74>5000][c].corr(b[b.populacao_5_74>5000][Y],method="spearman") for c in X4},
  "pearson_ponderado_pop":{c:wcorr(b[c],b[Y],b.populacao_5_74) for c in X4}}), "sensibilidade_correlacao")

# ---------- regressões (associação ajustada, não causal)
m = b.copy(); m["log_renda"]=np.log(m.renda_media_pc); m["log_pib"]=np.log(m.pib_per_capita)
PRED = ["log_renda","alfabetizacao_pct","esgoto_adequado_pct","log_pib","pct_mal_definidas"]
Z = (m[PRED]-m[PRED].mean())/m[PRED].std()
D = pd.get_dummies(m.regiao)[["Norte","Nordeste","Sul","Centro-Oeste"]].astype(float)
linhas=[]; ajuste=[]
def reg(nome, y, X, w=None):
    X = sm.add_constant(X); mod = (sm.OLS(y,X) if w is None else sm.WLS(y,X,weights=w)).fit(cov_type="HC3")
    ci = mod.conf_int()
    for v in X.columns: linhas.append(dict(modelo=nome,variavel=v,coef=mod.params[v],ic95_inf=ci.loc[v,0],ic95_sup=ci.loc[v,1],p=mod.pvalues[v]))
    ajuste.append(dict(modelo=nome,r2=mod.rsquared,n=int(mod.nobs)))
reg("A_so_socioeconomico", m[Y], Z)
reg("B_com_regiao", m[Y], pd.concat([Z,D],axis=1))
reg("C_ponderado_pop", m[Y], pd.concat([Z,D],axis=1), m.populacao_5_74)
for g in ["externas","nao_transmissiveis","infecciosas"]: reg(f"D_{g}", m[f"taxa_{g}_padronizada"], pd.concat([Z,D],axis=1))
reg("E_corrigida_mal_def", m["taxa_evitaveis_corrigida_mal_def"], pd.concat([Z.drop(columns="pct_mal_definidas"),D],axis=1))
reg("F_so_regiao", m[Y], D)
tab(pd.DataFrame(linhas).set_index(["modelo","variavel"]), "regressoes"); tab(pd.DataFrame(ajuste).set_index("modelo"), "regressoes_ajuste")
Xv = sm.add_constant(Z); tab(pd.DataFrame({"vif":[vif(Xv.values,i) for i in range(1,Xv.shape[1])]},index=PRED), "vif")

# ---------- agrupamentos (sem usar a mortalidade como entrada)
CL = ["log_renda","alfabetizacao_pct","esgoto_adequado_pct","log_pib"]
S = StandardScaler().fit_transform(m[CL])
sil = {k: silhouette_score(S, KMeans(k,n_init=20,random_state=42).fit_predict(S), sample_size=3000, random_state=42) for k in range(2,8)}
tab(pd.Series(sil,name="silhueta").to_frame(), "clusters_silhueta")
K = 4  # escolha de interpretação; a silhueta de cada k fica registrada
lab = KMeans(K,n_init=20,random_state=42).fit_predict(S)
estab = np.mean([adjusted_rand_score(lab, KMeans(K,n_init=20,random_state=s).fit_predict(S)) for s in range(5)])
ordem = pd.Series(m.renda_media_pc).groupby(lab).median().sort_values().index
b["grupo_municipal"] = pd.Series(lab,index=b.index).map({v:f"Grupo {i+1}" for i,v in enumerate(ordem)})
perf = b.groupby("grupo_municipal")[X4+[Y,"pct_mal_definidas"]].median(); perf["municipios"]=b.grupo_municipal.value_counts()
perf = perf.join(agregada(["grupo_municipal"]).add_prefix("agregada_")); tab(perf,"clusters_perfil")
tab(pd.crosstab(b.grupo_municipal,b.regiao)[REG],"clusters_regiao")
plt.figure(figsize=(8,4.5))
for i,g in enumerate(sorted(b.grupo_municipal.unique())):
    x=b[b.grupo_municipal==g]; plt.scatter(x.renda_media_pc,x.alfabetizacao_pct,s=4,alpha=.4,label=g)
plt.xscale("log"); plt.xlabel("renda per capita (R$, log)"); plt.ylabel("alfabetização (%)"); plt.legend(frameon=False,markerscale=3); plt.title("Agrupamentos de municípios (K-means)"); salvar("fig08_clusters")

# ---------- série 2015-2024
s = pd.read_csv(RAIZ/"dados/base_final/serie_uf_2015_2024.csv")
t = s.pivot_table(index="ano",columns="grupo",values="obitos",aggfunc="sum").fillna(0)
t["total"]=t.sum(axis=1); t["evitaveis"]=t[EVIT].sum(axis=1); t["covid"]=s[s.covid].groupby("ano").obitos.sum().reindex(t.index).fillna(0)
t["pct_evitaveis"]=100*t.evitaveis/t.total; t["pct_evitaveis_sem_covid"]=100*t.evitaveis/(t.total-t.covid); t["pct_mal_definidas"]=100*t.mal_definidas/t.total
tab(t,"serie_brasil")
fig,ax=plt.subplots(1,2,figsize=(12,4))
for c,l in [("total","Todos os óbitos"),("evitaveis","Evitáveis (lista oficial)"),("covid","Covid-19 (B34.2)")]: ax[0].plot(t.index,t[c]/1000,marker="o",label=l)
ax[0].set_ylabel("mil óbitos, 5-74 anos"); ax[0].legend(frameon=False); ax[0].set_ylim(0)
for c,l in [("pct_evitaveis","sobre todos os óbitos"),("pct_evitaveis_sem_covid","excluindo Covid-19")]: ax[1].plot(t.index,t[c],marker="o",label=l)
ax[1].set_ylabel("% evitáveis"); ax[1].set_ylim(0,80); ax[1].legend(frameon=False); salvar("fig09_tendencia")
ev = s[s.grupo.isin(EVIT)].pivot_table(index="ano",columns="grupo",values="obitos",aggfunc="sum"); tab(ev,"serie_subgrupos")

# ---------- principais causas e priorização
top = sim[sim.grupo.isin(EVIT)].assign(c3=lambda x:x.causa.str[:3]).groupby(["c3","grupo"]).obitos.sum().sort_values(ascending=False).head(15); tab(top.to_frame(),"top_causas")
# prioridade: municípios >= 20 mil, taxa >= percentil 80 nacional; excesso = óbitos/ano acima da mediana nacional (taxa padronizada)
p = b[(b.populacao_5_74>=20000)&(b[Y]>=b[Y].quantile(.8))].copy()
p["excesso_indicativo_ano"] = (p[Y]-b[Y].median())*p.populacao_5_74/1e5
sub=[f"taxa_{g}_padronizada" for g in EVIT]
rel = pd.DataFrame({c:p[c]/max(br[c.split('taxa_')[1].rsplit('_padronizada')[0]].iloc[0],1e-9) for c in sub if "imuno" not in c and "maternas" not in c})
p["grupo_mais_acima_do_brasil"]=rel.idxmax(axis=1).str.replace("taxa_","").str.replace("_padronizada","")
p=p.sort_values("excesso_indicativo_ano",ascending=False)
tab(p[["municipio","uf","populacao_5_74",Y,"pct_mal_definidas","grupo_mais_acima_do_brasil","excesso_indicativo_ano"]].head(25).set_index("municipio"),"prioridades_top25")
b.drop(columns="_br").to_csv(RAIZ/"dados/base_final/base_municipal.csv",index=False,float_format="%.4f")
resumo={"anomalias":an,"cluster_estabilidade_ari":estab,"n_prioritarios":len(p),"excesso_prioritarios_ano":float(p.excesso_indicativo_ano.sum()),"prioritarios_perfil":p.grupo_mais_acima_do_brasil.value_counts().to_dict()}
(OUT/"resumo.json").write_text(json.dumps(resumo,indent=2,ensure_ascii=False)); print(resumo)
