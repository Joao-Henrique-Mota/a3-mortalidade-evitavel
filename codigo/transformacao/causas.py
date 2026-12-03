"""Lista de causas evitáveis, 5 a 74 anos (nota técnica DATASUS, em referencias/).
Códigos sem ponto, como no SIM. 'A00-A09' inclui todos os subcódigos do intervalo."""
GRUPOS = {
 "imunoprevencao": "A17,A19,A34-A37,A80,B05,B06,B16,G000",
 "infecciosas": "A15,A16,A18,B90,A00-A09,B20-B24,B15,B17-B19,A50-A59,A63-A64,N70-N76,I00-I09,"
    "J00-J01,J028-J029,J038-J039,J04-J05,J06,J10-J22,L02-L08,N390,"
    "A20-A22,A27,A30,A77,A82,A90-A91,A923,A95,A985,B03,B55,B570-B572,B65,"
    "A23-A26,A28,A31-A32,A38,A39-A41,A46,A692,J020,J030,B50-B53,B54,G001-G009,G01",
 "nao_transmissiveis": "C00,C43-C44,C22,C16,C18-C21,C01-C06,C09-C10,C12-C14,C32,C15,C33-C34,C50,C53,C62,C73,"
    "C81,C91,C92,E01-E05,E10-E14,E66,F10,I426,K292,K70,K860,G40-G41,I10-I13,I20-I25,I70,I50,I60-I69,"
    "J40-J47,J81,K25-K28,K35,J60-J70,K40-K46,K56,K80-K83,N18",
 "maternas": "O00-O26,O29-O99",
 "externas": "V01-V99,W00-W19,W65-W74,X00-X09,X40-X49,X60-X84,X85-Y09,Y35-Y36,Y60-Y69,Y83-Y84,Y70-Y82,"
    "W20-W49,W50-W64,W75-W84,W85-W99,X10-X19,X20-X29,X30-X39,X58-X59,Y40-Y59,Y10-Y34",
}
EXCECOES = {"N736"}          # nota: N70-N76, exceto N73.6
MAL_DEFINIDAS = "R00-R94,R96-R99"

def _casa(codigo, item):
    ini, _, fim = item.partition("-"); fim = fim or ini
    n = len(ini)
    return len(codigo) >= n and ini <= codigo[:n] <= fim

def classificar(codigo):
    if codigo not in EXCECOES:
        achados = [g for g, regras in GRUPOS.items() if any(_casa(codigo, i) for i in regras.split(","))]
        assert len(achados) <= 1, (codigo, achados)
        if achados: return achados[0]
    if any(_casa(codigo, i) for i in MAL_DEFINIDAS.split(",")): return "mal_definidas"
    return "demais"
