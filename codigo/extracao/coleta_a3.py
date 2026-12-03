"""Projeto A3 - Etapa de EXTRACAO (rodar no Google Colab ou em PC com internet).

Fontes: SIM (Ministerio da Saude), SIDRA (IBGE) e Ipeadata (IPEA).
Saida: coleta_a3.zip. Cada download fica registrado em log_extracao.json
(URL, data/hora, tamanho e SHA-256). Nenhum dado e criado ou estimado aqui.
"""
import hashlib, json, time, zipfile, datetime as dt
from pathlib import Path
import pandas as pd
import requests

SAIDA = Path("coleta_a3"); BRUTO = Path("brutos_sim")
SAIDA.mkdir(exist_ok=True); BRUTO.mkdir(exist_ok=True)
ANOS = range(2015, 2025)            # serie por UF (tendencia)
ANOS_MUNICIPIO = {2022, 2023, 2024}  # recorte municipal (em torno do Censo 2022)
# Padrao conferido na pagina oficial apenas para 2024; para os demais anos e testado aqui.
URL_SIM = "https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/SIM/csv/Mortalidade_Geral_{ano}_csv.zip"
LOG = {"downloads": [], "sim": {}, "erros": []}

def agora(): return dt.datetime.now(dt.timezone.utc).isoformat()

def pedir(url, tentativas=3, **kw):
    for i in range(tentativas):
        try:
            r = requests.get(url, timeout=300, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i == tentativas - 1: raise
            time.sleep(5 * (i + 1))

def registrar(url, conteudo_sha, tamanho):
    LOG["downloads"].append({"url": url, "quando_utc": agora(), "bytes": tamanho, "sha256": conteudo_sha})

def baixar_json(url, nome):
    r = pedir(url); registrar(url, hashlib.sha256(r.content).hexdigest(), len(r.content))
    (SAIDA / nome).write_bytes(r.content)
    return r.json()

# ---------------- 1. IBGE / SIDRA ----------------
META = "https://servicodados.ibge.gov.br/api/v3/agregados/{t}/metadados"
UFS = [11,12,13,14,15,16,17,21,22,23,24,25,26,27,28,29,31,32,33,35,41,42,43,50,51,52,53]

def sidra(tabela, nome, variaveis="allxp", periodo="2022", filtro_classe=None, filtro_categoria=None):
    """Consulta por UF (a API limita o volume por requisicao)."""
    meta = baixar_json(META.format(t=tabela), f"meta_{tabela}.json")
    print(f"  tabela {tabela}: {meta['nome']}")
    extra = ""
    if filtro_classe:
        cl = next(c for c in meta["classificacoes"] if filtro_classe in c["nome"].lower())
        ids = [str(c["id"]) for c in cl["categorias"]
               if filtro_categoria is None or c["nome"] in filtro_categoria]
        if not ids: raise ValueError(f"nenhuma categoria selecionada na tabela {tabela}")
        extra = f"/c{cl['id']}/{','.join(ids)}"
    linhas, cab = [], None
    for uf in UFS:
        url = (f"https://apisidra.ibge.gov.br/values/t/{tabela}/n6/in%20n3%20{uf}"
               f"/v/{variaveis}/p/{periodo}{extra}")
        r = pedir(url); registrar(url, hashlib.sha256(r.content).hexdigest(), len(r.content))
        dados = r.json(); cab = dados[0]; linhas += dados[1:]
    df = pd.DataFrame(linhas).rename(columns=cab)
    df.to_csv(SAIDA / f"{nome}.csv.gz", index=False)
    print(f"  -> {len(df)} linhas")

FAIXAS = [f"{i} a {i+4} anos" for i in range(5, 75, 5)]

def coletar_ibge():
    tarefas = [
        ("ibge_populacao_idade", dict(tabela=9514, filtro_classe="idade", filtro_categoria=FAIXAS)),
        ("ibge_alfabetizacao",   dict(tabela=9543)),
        ("ibge_esgoto",          dict(tabela=6805, filtro_classe="esgot")),
        ("ibge_renda",           dict(tabela=10295)),
        ("ibge_pib",             dict(tabela=5938, variaveis="37", periodo="2022")),
    ]
    for nome, args in tarefas:
        try: sidra(nome=nome, **args)
        except Exception as e:
            LOG["erros"].append(f"{nome}: {e!r}"); print("  FALHOU", nome, e)

# ---------------- 2. IPEA / Ipeadata ----------------
def coletar_ipea():
    base = "http://www.ipeadata.gov.br/api/odata4/"
    for serie in ["ADH_IDHM"]:
        try:
            j = baixar_json(base + f"ValoresSerie(SERCODIGO='{serie}')", f"ipea_{serie}.json")
            print(f"  {serie}: {len(j['value'])} valores")
            if not j["value"]: LOG["erros"].append(f"ipea {serie}: serie vazia")
            baixar_json(base + f"Metadados('{serie}')", f"ipea_{serie}_meta.json")
        except Exception as e:
            LOG["erros"].append(f"ipea {serie}: {e!r}"); print("  FALHOU", serie, e)

# ---------------- 3. SIM / DATASUS ----------------
COLS = ["TIPOBITO", "IDADE", "SEXO", "RACACOR", "CODMUNRES", "CAUSABAS", "CONTADOR"]

def agregar_zip(caminho, ano):
    """Filtra residentes de 5 a 74 anos e agrega sem classificar as causas."""
    q = dict(lidos=0, fetais=0, idade_invalida=0, fora_5_74=0, sem_municipio=0, sem_causa=0, mantidos=0)
    mun, uf, ids = [], [], []
    with zipfile.ZipFile(caminho) as z:
        nome = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(nome) as f:
            for c in pd.read_csv(f, sep=";", dtype=str, encoding="latin-1", chunksize=200_000,
                                 usecols=lambda x: x.strip().upper() in COLS):
                c.columns = c.columns.str.strip().str.upper()
                q["lidos"] += len(c)
                if "CONTADOR" in c: ids.append(c["CONTADOR"])
                fetal = c["TIPOBITO"].eq("1"); q["fetais"] += int(fetal.sum()); c = c[~fetal]
                # IDADE: 1o digito = unidade (4 = anos; 5 = 100 anos ou mais)
                cod = c["IDADE"].fillna("").str.strip()
                valida = cod.str.fullmatch(r"[0-5]\d\d") & ~cod.isin(["000", "999"])
                q["idade_invalida"] += int((~valida).sum()); c, cod = c[valida], cod[valida]
                anos = pd.Series(0, index=c.index)
                anos[cod.str[0] == "4"] = cod[cod.str[0] == "4"].str[1:].astype(int)
                anos[cod.str[0] == "5"] = 100 + cod[cod.str[0] == "5"].str[1:].astype(int)
                alvo = anos.between(5, 74); q["fora_5_74"] += int((~alvo).sum())
                c, anos = c[alvo].copy(), anos[alvo]
                ini = (anos // 5) * 5
                c["faixa"] = ini.astype(str) + "-" + (ini + 4).astype(str)
                cm = c["CODMUNRES"].fillna("").str.strip()
                ok = cm.str.fullmatch(r"\d{6,7}")
                q["sem_municipio"] += int((~ok).sum())
                c["codmun6"] = cm.str[:6].where(ok, "IGNORADO")
                c["uf"] = c["codmun6"].str[:2].where(ok, "IG")
                q["sem_causa"] += int(c["CAUSABAS"].isna().sum())
                c["causa"] = c["CAUSABAS"].fillna("SEM").str.strip().str.upper()
                c["sexo"] = c["SEXO"].fillna("IGN"); c["raca"] = c["RACACOR"].fillna("IGN")
                q["mantidos"] += len(c)
                uf.append(c.groupby(["uf", "faixa", "sexo", "raca", "causa"]).size())
                if ano in ANOS_MUNICIPIO:
                    mun.append(c.groupby(["codmun6", "faixa", "sexo", "causa"]).size())
    if ids:
        todos = pd.concat(ids).dropna(); q["contador_repetido"] = int(todos.duplicated().sum())
    def fechar(partes, destino):
        s = pd.concat(partes); s = s.groupby(level=list(range(s.index.nlevels))).sum()
        s.rename("obitos").reset_index().assign(ano=ano).to_csv(SAIDA / destino, index=False)
    fechar(uf, f"sim_uf_{ano}.csv.gz")
    if mun: fechar(mun, f"sim_municipio_{ano}.csv.gz")
    return q

def coletar_sim():
    for ano in ANOS:
        url = URL_SIM.format(ano=ano); destino = BRUTO / f"sim_{ano}.zip"
        try:
            if not destino.exists():   # aceita tambem arquivo enviado manualmente
                sha, n, parcial = hashlib.sha256(), 0, destino.with_suffix(".parcial")
                with pedir(url, stream=True) as r, open(parcial, "wb") as f:
                    for bloco in r.iter_content(1 << 20):
                        f.write(bloco); sha.update(bloco); n += len(bloco)
                parcial.rename(destino); registrar(url, sha.hexdigest(), n)
            LOG["sim"][ano] = agregar_zip(destino, ano)
            print(" ", ano, LOG["sim"][ano])
        except Exception as e:
            LOG["erros"].append(f"SIM {ano}: {e!r}"); print("  FALHOU SIM", ano, e)

if __name__ == "__main__":
    print("IBGE"); coletar_ibge()
    print("IPEA"); coletar_ipea()
    print("SIM (demora: arquivos grandes)"); coletar_sim()
    (SAIDA / "log_extracao.json").write_text(json.dumps(LOG, indent=2, ensure_ascii=False))
    with zipfile.ZipFile("coleta_a3.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in SAIDA.iterdir(): z.write(p, p.name)
    print(f"\nPronto: coleta_a3.zip ({Path('coleta_a3.zip').stat().st_size/1e6:.1f} MB)")
    print("Erros:", LOG["erros"] or "nenhum")
