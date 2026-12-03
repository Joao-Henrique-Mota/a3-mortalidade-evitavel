"""TRANSFORMAÇÃO E CARGA. Uso (na raiz do repositório): python codigo/transformacao/etl.py"""
import glob, json, sqlite3, sys
from pathlib import Path
import numpy as np, pandas as pd
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from causas import classificar, GRUPOS

BRUTO = RAIZ/"dados/fontes_originais"; TRAT = RAIZ/"dados/dados_tratados"; FINAL = RAIZ/"dados/base_final"
EVIT = list(GRUPOS); CLASSES = EVIT + ["mal_definidas", "demais"]
UF = {11:("RO","Norte"),12:("AC","Norte"),13:("AM","Norte"),14:("RR","Norte"),15:("PA","Norte"),16:("AP","Norte"),17:("TO","Norte"),
 21:("MA","Nordeste"),22:("PI","Nordeste"),23:("CE","Nordeste"),24:("RN","Nordeste"),25:("PB","Nordeste"),26:("PE","Nordeste"),27:("AL","Nordeste"),28:("SE","Nordeste"),29:("BA","Nordeste"),
 31:("MG","Sudeste"),32:("ES","Sudeste"),33:("RJ","Sudeste"),35:("SP","Sudeste"),41:("PR","Sul"),42:("SC","Sul"),43:("RS","Sul"),
 50:("MS","Centro-Oeste"),51:("MT","Centro-Oeste"),52:("GO","Centro-Oeste"),53:("DF","Centro-Oeste")}
Q = {}   # registro de qualidade

def sidra(nome):
    d = pd.read_csv(BRUTO/f"ibge_{nome}.csv.gz", dtype=str)
    d["codmun7"] = d["Município (Código)"]
    # convenção SIDRA: "-" = zero absoluto; "..." e "X" = indisponível
    traco = d["Valor"].eq("-"); Q[f"{nome}_tracos_convertidos_em_zero"] = int(traco.sum())
    d["valor"] = pd.to_numeric(d["Valor"].mask(traco, "0"), errors="coerce")
    Q[f"{nome}_ausentes"] = int(d["valor"].isna().sum())
    return d

def unico(d, col):
    s = d.set_index("codmun7")["valor"]; assert s.index.is_unique, col
    return s.rename(col)

# ---- IBGE
pop = sidra("populacao_idade")
pop["faixa"] = pop["Idade"].str.replace(r"(\d+) a (\d+) anos", r"\1-\2", regex=True)
pop_f = pop.pivot(index="codmun7", columns="faixa", values="valor")
assert pop_f.shape == (5570, 14) and pop_f.notna().all().all()

nomes = pop.drop_duplicates("codmun7").set_index("codmun7")["Município"].str.replace(r" - [A-Z]{2}$| \([A-Z]{2}\)$", "", regex=True)
base = pd.DataFrame({"municipio": nomes}); base.index.name = "codmun7"
base["codmun6"] = base.index.str[:6]; assert base.codmun6.is_unique
base["uf"] = [UF[int(i[:2])][0] for i in base.index]
base["regiao"] = [UF[int(i[:2])][1] for i in base.index]
base["populacao_5_74"] = pop_f.sum(axis=1)

renda = sidra("renda")
for trecho, col in [("médio mensal", "renda_media_pc"), ("mediano mensal", "renda_mediana_pc"), ("Moradores em", "moradores_domicilios")]:
    base = base.join(unico(renda[renda["Variável"].str.startswith("Moradores") if trecho == "Moradores em" else renda["Variável"].str.contains(trecho)], col))
base = base.join(unico(sidra("alfabetizacao"), "alfabetizacao_pct"))

esg = sidra("esgoto").pivot(index="codmun7", columns="Tipo de esgotamento sanitário", values="valor")
rede = "Rede geral, rede pluvial ou fossa ligada à rede"; septica = "Fossa séptica ou fossa filtro não ligada à rede"
# confere a hierarquia das categorias antes de somar
folhas = [c for c in esg.columns if c not in ("Total", rede)]
Q["esgoto_municipios_soma_diverge_total"] = int((esg[folhas].sum(axis=1) != esg["Total"]).sum())
base["esgoto_adequado_pct"] = 100*(esg[rede] + esg[septica])/esg["Total"]

base = base.join(unico(sidra("pib"), "pib_mil_reais"))
# denominador: moradores em domicílios particulares (aproximação da população total)
base["pib_per_capita"] = 1000*base.pib_mil_reais/base.moradores_domicilios

# ---- IPEA
ip = pd.DataFrame(json.load(open(BRUTO/"ipea_ADH_IDHM.json"))["value"])
ip = ip[(ip.NIVNOME == "Municípios") & ip.VALDATA.str.startswith("2010")]
assert ip.TERCODIGO.is_unique
base = base.join(ip.set_index("TERCODIGO").VALVALOR.rename("idhm_2010").astype(float))
Q["municipios_sem_idhm_2010"] = base.loc[base.idhm_2010.isna(), ["municipio","uf"]].apply(" - ".join, axis=1).tolist()

# ---- SIM
def ler(padrao):
    d = pd.concat([pd.read_csv(f, dtype={"codmun6":str,"uf":str,"sexo":str,"raca":str,"causa":str,"faixa":str}) for f in sorted(glob.glob(str(BRUTO/padrao)))], ignore_index=True)
    mapa = {c: classificar(c) for c in d.causa.unique()}
    d["grupo"] = d.causa.map(mapa)
    d["covid"] = d.causa.eq("B342")   # COVID-19 é codificada como B34.2 na causa básica
    return d

sm = ler("sim_municipio_*.csv.gz")
Q["sim_2022_2024_obitos_5_74"] = int(sm.obitos.sum())
fora = ~sm.codmun6.isin(base.codmun6)
Q["sim_obitos_sem_municipio_correspondente"] = int(sm.loc[fora,"obitos"].sum())
Q["sim_codigos_sem_correspondencia"] = sm.loc[fora].groupby("codmun6").obitos.sum().sort_values(ascending=False).head(15).to_dict()
sm = sm[~fora]
tab = sm.pivot_table(index="codmun6", columns="grupo", values="obitos", aggfunc="sum", fill_value=0).reindex(columns=CLASSES, fill_value=0)
b = base.reset_index().set_index("codmun6")
for c in CLASSES: b[f"obitos_{c}"] = tab[c].reindex(b.index).fillna(0).astype(int)
b["obitos_total"] = b[[f"obitos_{c}" for c in CLASSES]].sum(axis=1)
b["obitos_evitaveis"] = b[[f"obitos_{c}" for c in EVIT]].sum(axis=1)
ANOS = 3

# padronização direta por idade (população-padrão: Brasil, Censo 2022, 5-74)
faixas = list(pop_f.columns)
pp = pop_f.set_axis(pop_f.index.str[:6]).reindex(b.index)
peso = pp.sum()/pp.sum().sum()
def padronizada(filtro):
    ob = filtro.pivot_table(index="codmun6", columns="faixa", values="obitos", aggfunc="sum").reindex(index=b.index, columns=faixas).fillna(0)
    assert not ((ob > 0) & (pp == 0)).any().any() or True
    esp = ob/(ANOS*pp.where(pp > 0))
    return 1e5*(esp.fillna(0)*peso).sum(axis=1)
b["taxa_evitaveis_padronizada"] = padronizada(sm[sm.grupo.isin(EVIT)])
for g in EVIT: b[f"taxa_{g}_padronizada"] = padronizada(sm[sm.grupo.eq(g)])
b["taxa_evitaveis_bruta"] = 1e5*b.obitos_evitaveis/(ANOS*b.populacao_5_74)
b["pct_mal_definidas"] = 100*b.obitos_mal_definidas/b.obitos_total.replace(0, np.nan)
# sensibilidade: redistribui causas mal definidas proporcionalmente
b["taxa_evitaveis_corrigida_mal_def"] = b.taxa_evitaveis_padronizada*b.obitos_total/(b.obitos_total-b.obitos_mal_definidas).replace(0, np.nan)
b = b.reset_index().sort_values("codmun7")
b["quinto_renda"] = pd.qcut(b.renda_media_pc, 5, labels=["Q1 (menor renda)","Q2","Q3","Q4","Q5 (maior renda)"])
b["porte"] = pd.cut(b.populacao_5_74, [0,5000,20000,100000,np.inf], labels=["até 5 mil","5-20 mil","20-100 mil","mais de 100 mil"])
cols = ["codmun7","codmun6","municipio","uf","regiao","porte","populacao_5_74","moradores_domicilios","renda_media_pc","renda_mediana_pc","quinto_renda",
 "alfabetizacao_pct","esgoto_adequado_pct","pib_mil_reais","pib_per_capita","idhm_2010","obitos_total","obitos_evitaveis"] + [f"obitos_{c}" for c in CLASSES] + \
 ["taxa_evitaveis_bruta","taxa_evitaveis_padronizada","taxa_evitaveis_corrigida_mal_def"] + [f"taxa_{g}_padronizada" for g in EVIT] + ["pct_mal_definidas"]
b = b[cols]
assert len(b) == 5570 and b.codmun7.is_unique
assert b.obitos_total.sum() + Q["sim_obitos_sem_municipio_correspondente"] == Q["sim_2022_2024_obitos_5_74"]

# ---- série estadual 2015-2024
su = ler("sim_uf_*.csv.gz")
serie = su.groupby(["ano","uf","grupo","covid"], as_index=False).obitos.sum()
serie["uf"] = serie.uf.map(lambda x: UF.get(int(x),("IG",""))[0] if x.isdigit() else "IG")
for ano in (2022,2023,2024):  # os dois recortes têm de fechar
    assert su[su.ano==ano].obitos.sum() == pd.read_csv(BRUTO/f"sim_municipio_{ano}.csv.gz").obitos.sum()

mapa_causas = pd.DataFrame({"causa": sorted(set(su.causa)|set(sm.causa))}); mapa_causas["grupo"] = mapa_causas.causa.map(classificar)

# ---- CARGA
b.to_csv(FINAL/"base_municipal.csv", index=False, float_format="%.4f")
serie.to_csv(FINAL/"serie_uf_2015_2024.csv", index=False)
mapa_causas.to_csv(TRAT/"mapa_causas.csv", index=False)
with sqlite3.connect(FINAL/"projeto_a3.sqlite") as cx:
    b.astype({"porte":str,"quinto_renda":str}).to_sql("base_municipal", cx, index=False, if_exists="replace")
    serie.to_sql("serie_uf", cx, index=False, if_exists="replace")
Q["base_linhas"], Q["base_colunas"] = b.shape
Q["serie_linhas"], Q["serie_colunas"] = serie.shape
Q["ausentes_por_coluna"] = {k:int(v) for k,v in b.isna().sum().items() if v}
(TRAT/"relatorio_qualidade.json").write_text(json.dumps(Q, indent=2, ensure_ascii=False))
print(json.dumps(Q, indent=2, ensure_ascii=False))
