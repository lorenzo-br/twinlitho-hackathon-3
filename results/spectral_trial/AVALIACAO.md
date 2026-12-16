# TwinLitho — O que muda com um operador de Fourier

A liderança depende do objetivo. A Robust CNN obteve a maior média no novo teste de estresse entre os preditores diretos comparados aqui. Na entrega principal, o Hybrid + window foi o líder em fidelidade nominal.

## Comparação com a literatura

O LithoBench reúne mais de 120 mil recortes e mede tarefas de simulação óptica e otimização de máscaras. O OptiCo, por exemplo, reporta IoU para a tarefa direta de simulação e EPE, PVB e MSE para a tarefa inversa de máscara. O TwinLitho prediz dose EBL a partir de uma máscara-alvo e avalia a estrutura revelada sob ganho, espalhamento e deriva. [LithoBench](https://proceedings.neurips.cc/paper_files/paper/2023/hash/604b9fa9e1c16284e6517d923cf9ff20-Abstract-Datasets_and_Benchmarks.html) · [OptiCo](https://openaccess.thecvf.com/content/CVPR2026/papers/Son_Optical_Diffraction-based_Convolution_for_Semiconductor_Lithography_CVPR_2026_paper.pdf)

Como teste adicional, treinamos uma CNN espectral com dois blocos de Fourier de baixa frequência e um caminho em resolução nativa. A motivação vem do uso de operadores de Fourier em litografia computacional. Esta implementação é uma adaptação ao simulador EBL do TwinLitho. [Referência de operadores de Fourier em litografia](https://arxiv.org/abs/2207.04056)

## Resultados

IoU médio das duas sementes. O estresse novo contém 48 máscaras disjuntas dos conjuntos usados anteriormente e 24 perturbações conjuntas novas. Os modos refinados usam os mesmos 14 passos e a mesma função de custo para ambos os modelos.

| Método | Layouts oficiais | Bowties | Shift oficial | Estresse novo médio | Estresse novo p10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Robust CNN | 0,827 | 0,962 | 0,264 | 0,564 | 0,272 |
| CNN espectral | 0,817 | 0,915 | 0,274 | 0,550 | 0,268 |
| Robust CNN + 14 passos | 0,886 | 0,987 | 0,256 | 0,562 | 0,246 |
| CNN espectral + 14 passos | 0,888 | 0,985 | 0,243 | 0,561 | 0,239 |

- A CNN espectral ganhou 0,011 nos bowties oficiais com a semente 321 e perdeu 0,105 com a semente 821. No shift oficial a diferença trocou de sinal, de −0,013 para +0,032.
- Na nova auditoria, a diferença de IoU médio da CNN espectral direta frente à Robust CNN foi +0,001 e −0,028. O intervalo pareado de 95% na segunda semente foi de −0,034 a −0,023.
- Com a mesma otimização de 14 passos, as diferenças médias sob estresse novo foram inferiores a 0,001 em magnitude na primeira semente e de −0,003 na segunda. O refinamento reduziu a diferença de fidelidade nominal entre os preditores.

## Limites e reprodução

- São duas sementes de treino, simulador reduzido e layouts novos do mesmo gerador. As arquiteturas usam o mesmo orçamento de treino e a mesma regra de checkpoint. O ensaio mede estas instâncias do modelo e este protocolo de avaliação.
- O teste espectral usa 7.505 parâmetros, 288 máscaras de treino, 36 para validação e 18 épocas. A CNN original tem 1.505 parâmetros. Nenhuma máscara da auditoria nova foi usada na seleção de checkpoints.

```powershell
python spectral_trial.py train --seed 321
python spectral_trial.py train --seed 821
python spectral_trial.py score
```

[Benchmark principal](../benchmark_summary.csv) · [Resultados por split](benchmark_summary.csv) · [Auditoria nova](fresh_audit_summary.csv) · [Diferenças pareadas](paired_differences.csv) · [Protocolo](protocol.json)
