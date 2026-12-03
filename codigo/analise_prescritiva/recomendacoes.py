"""Recomendações. Cada item: título, evidência, interpretação, ação, justificativa, resultado esperado/indicador.
Os números das evidências vêm de resultados/*.csv (gerados pela análise)."""
from pathlib import Path
import json, pandas as pd
R = Path(__file__).resolve().parents[2]/"resultados"
def n(x, c=1): return f"{x:,.{c}f}".replace(",","X").replace(".",",").replace("X",".")
def carregar():
    q = pd.read_csv(R/"taxa_por_quinto.csv", index_col=0); br = pd.read_csv(R/"taxa_brasil.csv", index_col=0).iloc[0]
    sr = pd.read_csv(R/"spearman_por_regiao.csv", index_col=0); pq = pd.read_csv(R/"perfil_quintos.csv", index_col=0)
    s = pd.read_csv(R/"serie_brasil.csv", index_col=0); res = json.loads((R/"resumo.json").read_text())
    q1, q5 = q.iloc[0], q.iloc[-1]
    return [
     ("Não escolher prioridades só pela renda",
      f"No Brasil, o quinto de menor renda tem taxa de {n(q1.total)} e o de maior renda, {n(q5.total)}; o pico está no terceiro quinto ({n(q.total.max())}). A correlação renda-mortalidade vai de {n(sr.renda_media_pc.min(),2)} a {n(sr.renda_media_pc.max(),2)} entre as regiões.",
      "A renda sozinha identifica mal onde o problema registrado é maior, e o sentido da relação muda conforme a região.",
      "Combinar taxa padronizada, composição por causa, porte e qualidade do registro na definição de prioridades, comparando cada município com outros da mesma região.",
      "Evita deixar de fora municípios de renda intermediária com taxas altas.",
      "Painel regional revisado a cada nova base anual do SIM."),
     ("Tratar causas externas como agenda de várias secretarias",
      f"A taxa por causas externas é de {n(q1.externas)} no quinto de menor renda e {n(q5.externas)} no de maior ({n(100*(q1.externas/q5.externas-1),0)}% maior); o valor mais alto está no segundo quinto ({n(q.externas.max())}).",
      "É o grupo numeroso com a diferença mais clara entre faixas de renda. Os dados não mostram o mecanismo.",
      "Onde esse grupo se destaca, separar trânsito, agressões e outras causas e montar plano conjunto de saúde, trânsito, segurança e assistência social.",
      "A lista oficial classifica essas mortes como alvo de ações intersetoriais.",
      "Taxa de causas externas e de cada subtipo, por ano, com meta definida pelo gestor local."),
     ("Priorizar a linha de cuidado das doenças não transmissíveis",
      f"Elas respondem por {n(br.nao_transmissiveis)} dos {n(br.total)} óbitos evitáveis por 100 mil ao ano ({n(100*br.nao_transmissiveis/br.total,0)}%). Infarto (I21) e diabetes (E14) estão entre as três categorias mais frequentes.",
      "É o maior volume em todos os quintos de renda.",
      "Auditar o acompanhamento de hipertensão e diabetes e o tempo de resposta a infarto e AVC nos municípios com taxa alta.",
      "Os dados indicam onde está o volume. Eles não medem a qualidade dos serviços, por isso a primeira ação é diagnosticar.",
      "Cobertura de acompanhamento e tempo de atendimento (a coletar) e taxa do grupo no SIM."),
     ("Investigar primeiro os municípios maiores com taxas altas",
      f"{res['n_prioritarios']} municípios têm pelo menos 20 mil habitantes de 5 a 74 anos e taxa evitável padronizada igual ou superior ao percentil 80 nacional.",
      "Concentram volume suficiente para análise local mais estável.",
      f"Usar os {res['n_prioritarios']} municípios como lista inicial para investigar as causas, a qualidade dos registros e os serviços locais.",
      "A população maior reduz a oscilação aleatória da taxa.",
      "Diagnóstico local concluído e evolução da taxa e do grupo de causas destacado."),
     ("Melhorar o registro da causa da morte",
      f"A mediana de causas mal definidas é {n(pq.mal_def_mediana.iloc[0])}% no quinto de menor renda e {n(pq.mal_def_mediana.iloc[-1])}% no de maior. Municípios com mais causas mal definidas tendem a registrar menor taxa evitável.",
      "Parte do que parece taxa baixa pode refletir causa não identificada. Os dados não permitem medir o sub-registro de óbitos.",
      "Revisar declarações com causa mal definida e acompanhar o indicador junto com a mortalidade.",
      "Sem causa identificada, o município enxerga menos onde agir.",
      "Queda do percentual de causas mal definidas."),
     ("Ler a pandemia sem falsa melhora",
      f"A proporção de evitáveis caiu de {n(s.loc[2019,'pct_evitaveis'])}% em 2019 para {n(s.loc[2021,'pct_evitaveis'])}% em 2021; excluindo do total a causa básica B34.2, usada como marcador de Covid-19, foi de {n(s.loc[2019,'pct_evitaveis_sem_covid'])}% para {n(s.loc[2021,'pct_evitaveis_sem_covid'])}%.",
      "As contagens e as proporções contam aspectos diferentes. A participação dos evitáveis muda quando o total de óbitos aumenta.",
      "Em relatórios de gestão, mostrar contagens e proporções com o total completo e com o total sem B34.2.",
      "Impede concluir que a mortalidade evitável melhorou na crise.",
      "Relatórios publicados com as duas leituras."),
    ]
