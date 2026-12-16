# TwinLitho 3.21 — decisão geral

**Multiscale CNN oferece o equilíbrio escolhido pelo protocolo.** O método obteve utilidade 0,6710, qualidade 0,6743 e latência mediana ponderada de 3,2 ms por layout em uma thread.

O maior valor de utilidade foi 0,6747 com Window search. A regra de proximidade de desempenho favoreceu a opção mais rápida.

Foram triados 28 métodos, dos quais 16 passaram à confirmação independente. A confirmação usou 80 layouts com 32 perturbações e 40 layouts com 20 perturbações mais severas. As duas sementes primárias foram medidas nas duas partições. Os pesos, as tolerâncias e o desempate estão no protocolo. [Protocolo](../../OVERALL_PROTOCOL.md)

## Ranking confirmado

| Método | IoU nominal | IoU inédito | IoU estresse | p10 estresse | PSF alternativa | CPU ms | Utilidade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Window search | 0,903 | 0,958 | 0,525 | 0,178 | 0,786 | 9,8 | 0,6747 |
| Nominal CNN | 0,890 | 0,942 | 0,509 | 0,181 | 0,759 | 2,5 | 0,6717 |
| Multiscale CNN | 0,852 | 0,957 | 0,521 | 0,207 | 0,804 | 3,2 | 0,6710 |
| Hybrid + window | 0,934 | 0,984 | 0,518 | 0,146 | 0,786 | 46,9 | 0,6710 |
| Analytic refine | 0,892 | 0,976 | 0,525 | 0,182 | 0,827 | 33,9 | 0,6684 |
| Robust CNN | 0,822 | 0,949 | 0,528 | 0,223 | 0,814 | 2,4 | 0,6678 |
| Expanded window | 0,904 | 0,968 | 0,520 | 0,160 | 0,780 | 29,6 | 0,6643 |
| Spectral CNN | 0,819 | 0,929 | 0,521 | 0,226 | 0,805 | 3,5 | 0,6577 |
| Expanded ensemble | 0,808 | 0,947 | 0,526 | 0,219 | 0,838 | 9,4 | 0,6532 |
| Random ViT-S/14 + CNN | 0,835 | 0,963 | 0,520 | 0,207 | 0,796 | 102,8 | 0,6416 |
| Expanded robust refinement | 0,807 | 0,944 | 0,535 | 0,226 | 0,834 | 71,1 | 0,6413 |
| Physics Dice | 0,831 | 0,949 | 0,525 | 0,162 | 0,770 | 94,6 | 0,6315 |
| Physics 35 | 0,329 | 0,720 | 0,333 | 0,000 | 0,361 | 32,6 | 0,3404 |
| ML + refine 5 | 0,234 | 0,652 | 0,289 | 0,000 | 0,293 | 5,3 | 0,2949 |
| ML | 0,174 | 0,611 | 0,274 | 0,000 | 0,301 | 0,6 | 0,2715 |
| Uniform | 0,118 | 0,489 | 0,185 | 0,000 | 0,181 | 0,0 | 0,1979 |

[Fronteira qualidade × latência](pareto.png) · [Ranking completo](ranking.csv) · [Resultados por família](family_breakdown.csv)

## Comparações pareadas e sensibilidade

- Frente a `Hybrid + window`, a diferença de utilidade foi **+0,00005**, com IC pareado de 95% de −0,00484 a +0,00824.
- Frente a `Robust CNN`, a diferença de utilidade foi **+0,00325**, com IC pareado de 95% de −0,00071 a +0,00688.
- Frente a `Window search`, a diferença de utilidade foi **−0,00369**, com IC pareado de 95% de −0,00697 a −0,00005.
- Nas 16 combinações de pesos e custo por duplicação de latência, a regra escolheu Robust CNN em 6, Analytic refine em 5, Hybrid + window em 3, Multiscale CNN em 1, Nominal CNN em 1.
- Na terceira semente, a utilidade foi Multiscale CNN 0,6771, Window search 0,6734, Hybrid + window 0,6708, Robust CNN 0,6656.

[Intervalos pareados](paired_intervals.csv) · [Pesos e custo alternativos](ranking_sensitivity.csv) · [Terceira semente](third_seed_ranking.csv)

## Splits oficiais e execução virtual

| Método | Layouts inéditos | Bowties | Shift oficial | IoU virtual compensado | p10 virtual |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multiscale CNN | 0,858 | 0,966 | 0,254 | 0,775 | 0,457 |
| Window search | 0,905 | 0,955 | 0,275 | 0,745 | 0,314 |
| Hybrid + window | 0,929 | 0,987 | 0,272 | 0,740 | 0,108 |
| Robust CNN | 0,827 | 0,962 | 0,264 | 0,793 | 0,468 |

Foram simuladas 72 execuções compensadas por método com as mesmas trajetórias físicas de deriva em cada par. A latência de inferência é medida antes da execução virtual, cujo arquivo registra as restrições de dwell e quantização. A diferença de IoU virtual entre Robust CNN e o híbrido teve IC pareado de 95% de −0,004 a +0,117 ao reamostrar os 12 layouts dentro das famílias.

[CSV oficial da rodada](benchmark.csv) · [Métricas oficiais detalhadas](official_summary.csv) · [Execuções virtuais](virtual_pairs.csv) · [Receitas de demonstração](recipes)

## Decisão para a entrega

O `Hybrid + window` lidera a fidelidade nominal, com IoU 0,929 nos layouts oficiais e 0,987 nos bowties. A extensão virtual complementa o teste de dose inversa, que o enunciado mantém como protocolo primário. Isso favorece manter o híbrido para a entrega e relatar o custo em CPU e a sensibilidade sob deriva. [Enunciado do desafio](https://github.com/KenanElibol/TwinLitho/blob/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f/docs/CHALLENGE.md)

Para um orçamento de latência menor com fidelidade nominal ainda prioritária, `Window search` atingiu 0,905 no nominal e 0,275 no shift oficial. Com os pesos equilibrados, `Multiscale CNN` entrega a opção rápida. Na execução virtual compensada, a `Robust CNN` atingiu IoU 0,793 e teve o maior percentil 10 entre os finalistas avaliados.

Em pontos sob perturbações severas, a frequência de IoU zero foi 8,8% com a `Robust CNN` e 21,9% com o híbrido. Esse recorte explica parte da vantagem de robustez observada no teste. [Resultados por família](family_breakdown.csv)

## Transferência DINO com 90 layouts adicionais

O ensaio adicional usou máscaras e condições de processo novas, duas sementes e o mesmo cabeçote convolucional para cada variante ViT. Os backbones ficaram congelados. O controle aleatório ViT-S/16 usa a mesma resolução de 224 pixels do DINOv3 principal. A versão de 128 pixels mede a troca entre velocidade e precisão.

| Método | IoU nominal | IoU inédito | IoU estresse | p10 estresse | CPU ms | Utilidade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Window search | 0,904 | 0,960 | 0,528 | 0,208 | 21,6 | 0,6752 |
| Hybrid + window | 0,941 | 0,984 | 0,522 | 0,172 | 92,9 | 0,6737 |
| Multiscale CNN | 0,857 | 0,955 | 0,524 | 0,229 | 6,5 | 0,6713 |
| Robust CNN | 0,829 | 0,948 | 0,530 | 0,248 | 4,4 | 0,6700 |
| Random ViT-S/16 224 + CNN | 0,827 | 0,959 | 0,529 | 0,241 | 175,1 | 0,6429 |
| Random ViT-S/14 + CNN | 0,839 | 0,965 | 0,523 | 0,231 | 219,5 | 0,6422 |
| DINOv2-S/14 + CNN | 0,834 | 0,921 | 0,533 | 0,243 | 221,6 | 0,6378 |
| DINOv3-S/16 224 + CNN | 0,828 | 0,930 | 0,522 | 0,245 | 175,4 | 0,6358 |
| DINOv3-S/16 128 + CNN | 0,827 | 0,906 | 0,510 | 0,237 | 71,7 | 0,6316 |

O DINOv3 de 224 pixels atingiu p10 de 0,245 sob estresse. O controle aleatório obteve utilidade 0,6429 e o backbone pré-treinado, 0,6358. Reduzir a resolução para 128 pixels diminuiu a latência para 71,7 ms e reduziu o IoU nas geometrias inéditas de 0,930 para 0,906. A regra voltou a escolher `Multiscale CNN`, com utilidade 0,6713 em 6,5 ms.

[Comparações pareadas](dino_transfer/paired_intervals.csv) · [Scores oficiais](dino_transfer/official_summary.csv) · [Checkpoint DINOv3](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m)

## Limites

Os dados são sintéticos e a posição no ranking depende dos pesos de decisão. A etapa de confirmação usa máscaras distintas e processos não usados no treino, dentro das famílias e do simulador especificados. Os intervalos descrevem variabilidade entre layouts e condições nesses testes. O ensaio v2.0 usa um instrumento virtual.

## Reprodução

Os checkpoints ampliados e a referência da terceira semente ficam em `models/`. O terceiro checkpoint da Multiscale CNN fica em `results/attention_trial/1321/`. Use o checkout upstream fixado e os comandos abaixo a partir da pasta `TwinLitho_Hackathon`.

```powershell
python overall_trial.py confirm --seed 321
python overall_trial.py confirm --seed 821
python overall_trial.py rank
python overall_trial.py prepare-third
python overall_trial.py confirm --seed 1321
python overall_trial.py official
python overall_virtual.py
python overall_report.py
```
