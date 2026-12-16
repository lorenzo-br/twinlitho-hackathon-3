# TwinLitho — Avaliação experimental do DINOv2 ViT-S/14

O DINOv2 melhorou ligeiramente a média nominal em relação à Robust CNN. Perdeu nos bowties, no shift oficial e na cauda da auditoria de processo. Também aumentou o tempo de inferência. A Robust CNN liderou entre os preditores diretos deste ensaio em robustez e latência. O `Hybrid + window` liderou em fidelidade nos splits nominais da entrega principal. [Benchmark da entrega](../benchmark_summary.csv)

## Resultados

Média das estatísticas nas sementes 321 e 821. As métricas de qualidade são IoU. A latência corresponde à mediana por layout no split nominal, com uma thread de CPU e três predições aquecidas por método e layout.

| Modelo | Layouts oficiais | Bowties | Shift oficial | Estresse médio | Estresse p10 | PSF Moffat | CPU (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Robust CNN | 0,827 | 0,962 | 0,264 | 0,542 | 0,223 | 0,734 | 2,3 |
| Atenção local (Swin leve) | 0,838 | 0,966 | 0,266 | 0,535 | 0,206 | 0,701 | 5,6 |
| DINOv2 ViT-S/14 + CNN | 0,836 | 0,952 | 0,246 | 0,539 | 0,211 | 0,726 | 99,6 |
| ViT-S/14 aleatório + CNN | 0,837 | 0,966 | 0,250 | 0,537 | 0,209 | 0,694 | 99,5 |

- **DINOv2 contra a Robust CNN.** Ganho nominal de +0,009. A diferença foi positiva nas duas sementes, com intervalos pareados que incluem zero. As diferenças médias nos bowties e no shift oficial foram −0,010 e −0,018. O p10 de IoU caiu nas duas sementes. A latência foi 44× a da Robust CNN.
- **Efeito do pré-treinamento.** Frente ao ViT aleatório congelado, o DINOv2 ganhou +0,032 sob a PSF Moffat e +0,002 na média do estresse conjunto. A diferença conjunta foi pequena e os intervalos pareados incluem zero nas duas sementes. Nos bowties oficiais, a diferença frente ao controle aleatório foi −0,014, com queda nas duas sementes.
- **Em relação ao Swin leve.** O DINOv2 melhorou a média de IoU conjunto nas duas sementes. O Swin leve teve IoU mais alto nos bowties e no shift oficial, com custo de inferência menor.

## Protocolo

- O experimento usa o [checkpoint oficial `facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056), com SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`. São 22.056.576 parâmetros congelados, com uma cabeça convolucional de 7.697 parâmetros treináveis.
- A máscara alinhada é replicada para três canais e redimensionada para 224 × 224, sem recorte. Os tokens da grade 16 × 16 alimentam a cabeça de dose ao lado dos cinco canais físicos na resolução nativa de 80 × 80. O ViT aleatório usa a mesma arquitetura e a mesma cabeça treinável, com o encoder congelado e inicializado na semente 611.
- Cada cabeça treinou por 18 épocas nas 288 máscaras de referência. A seleção de checkpoint usou as 36 máscaras de validação. A avaliação inclui os splits oficiais, os conjuntos adicionais e uma auditoria de 32 layouts × 24 cenários conjuntos. A inferência cronometrada inclui o pré-processamento, o encoder, a fusão e a cabeça de dose. O cache foi usado durante o treino das cabeças.
- Os critérios de adoção exigiam ganho mínimo de 0,030 no p10, manutenção da média sob perturbação, perda nominal de até 0,010, ausência de pontes adicionais e até 10 ms por layout. As duas sementes ficaram abaixo das metas de p10, média sob estresse e latência. As conclusões valem para esta adaptação congelada e resolução de entrada.

## Reprodução

A partir da pasta `TwinLitho_Hackathon`, com PyTorch 2.4.0+cpu, Transformers 4.48.2 e o checkpoint oficial na pasta indicada:

```powershell
$model = "../.twinlitho-validation/models/dinov2-small"
$cache = "../.twinlitho-validation/models/dino-trial-cache"
python dino_trial.py cache --checkpoint $model --cache $cache
python dino_trial.py train --seed 321 --checkpoint $model --cache $cache
python dino_trial.py train --seed 821 --checkpoint $model --cache $cache
python dino_trial.py score --checkpoint $model --cache $cache
```

[Benchmark por split](benchmark_summary.csv) · [Auditoria](audit_summary.csv) · [Comparações pareadas](paired_differences.csv) · [Critérios de adoção](decision.json) · [Protocolo](protocol.json)
