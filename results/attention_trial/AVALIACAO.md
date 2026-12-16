# TwinLitho — Avaliação experimental de atenção local

A atenção em janelas aumentou a fidelidade nominal nas duas sementes, mas reduziu a robustez a perturbações conjuntas e aumentou o tempo de inferência. A Robust CNN continua sendo a melhor das três para cauda de desempenho e latência.

## Resultados

Média aritmética das estatísticas das sementes 321 e 821. As colunas oficiais e de robustez usam IoU. O tempo é a mediana por layout no split nominal, em uma thread de CPU.

| Modelo | Parâmetros | Layouts oficiais | Bowties | Mudança oficial | Estresse médio | Estresse p10 | PSF Moffat | CPU (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Robust CNN | 1505 | 0.827 | 0.962 | 0.264 | 0.542 | 0.223 | 0.734 | 2.10 |
| Atenção local (estilo Swin) | 5673 | 0.838 | 0.966 | 0.266 | 0.535 | 0.206 | 0.701 | 5.50 |
| CNN multiescala | 6081 | 0.858 | 0.966 | 0.254 | 0.530 | 0.201 | 0.703 | 2.93 |

- A atenção local ganhou **+0.011** em layouts oficiais e **+0.005** em bowties frente à Robust CNN. Os ganhos na mudança oficial foram de aproximadamente **+0.002** nas duas sementes, com intervalos pareados que incluem zero.
- No conjunto independente de 32 layouts e 24 perturbações conjuntas, o p10 caiu **0.017** em média. As diferenças por semente foram **−0.019** e **−0.016**. A latência medida foi **2.6×** a da Robust CNN.
- A CNN multiescala teve a maior fidelidade nominal nos layouts oficiais e ficou praticamente empatada com a atenção nos bowties. Sob perturbações conjuntas, a atenção ficou acima desse controle na média nas duas sementes, enquanto a Robust CNN original liderou a comparação.

## Protocolo e limites

- O modelo experimental usa dois blocos de atenção em janelas 5 × 5, com deslocamento alternado, em uma grade 40 × 40 e uma conexão convolucional à resolução 80 × 80. O controle conserva esse caminho multiescala e usa convoluções agrupadas com orçamento semelhante de parâmetros.
- Os três modelos usam as mesmas cinco entradas, o prior analítico, as 288 máscaras de treino e a mesma perda física robusta. As arquiteturas experimentais treinaram por 18 épocas de CPU, com lote de 12 e seleção de checkpoint nas 36 máscaras de validação. Os pesos congelados da Robust CNN de referência foram reavaliados no mesmo processo para medir inferência e pontuação.
- A comparação da atenção com a Robust CNN usa 12 layouts nominais, 8 bowties e 12 layouts sob a mudança oficial, além dos conjuntos adicionais. Em cada caso o tempo foi medido em cinco predições aquecidas. Os intervalos pareados reamostram layouts dentro de cada família e consideram os cenários simulados fixos.
- O critério pré-definido exigia ganho de pelo menos +0.030 no p10, manutenção da média conjunta, perda nominal de até 0.010 por split, nenhuma ponte adicional e até 10 ms por layout. As duas sementes atenderam aos critérios nominais, de pontes e de latência. Ambas ficaram abaixo do critério de p10 e de média conjunta. A conclusão se aplica à configuração de atenção local avaliada.

## Reprodução

Na raiz de `TwinLitho_Hackathon` com as dependências já instaladas e o checkout TwinLitho fixado:

```powershell
python attention_trial.py train --seed 321
python attention_trial.py train --seed 821
python attention_trial.py score
```

[Resultados por split](benchmark_summary.csv) · [Auditoria por semente](audit_summary.csv) · [Comparações pareadas](paired_differences.csv) · [Critérios de adoção](decision.json)
