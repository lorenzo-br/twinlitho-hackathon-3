# TwinLitho — protocolo para a decisão geral

## Critério e hipóteses

O objetivo é escolher uma configuração para o desafio 3.21, que pede um mapa de dose sob condições nominais e usa IoU por layout como métrica principal. A hipótese é que previsões treinadas em uma janela mais ampla ou refinadas com múltiplos cenários podem ampliar a robustez sem perder o detalhe nominal. A comparação mede também latência e casos em que o padrão desenvolvido fica vazio. [Enunciado oficial do TwinLitho](https://github.com/KenanElibol/TwinLitho/blob/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f/docs/CHALLENGE.md)

Os pesos da qualidade são 30% para linhas, pontos e anéis nominais, 20% para bowties e composições geométricas nominais, 30% para IoU médio sob perturbações, 15% para o percentil 10 sob perturbações e 5% para transferência entre PSFs. A utilidade subtrai 0,005 por duplicação de latência acima de 2 ms, em uma thread de CPU. A confirmação típica pesa dois terços e a severa, um terço. Diferenças de utilidade de até 0,005 favorecem o caminho mais rápido quando as perdas de IoU frente ao líder cabem em 0,010 na média sob estresse, 0,015 no percentil 10 e 0,015 nas geometrias inéditas. Avaliar também qualidade sem penalidade, pesos com mais ênfase em robustez e fidelidade, e custo dobrado.

## Comparações

- Baselines oficiais de exposição uniforme, otimização física, regressor e regressor com refinamento. Referências atuais de prior analítico, CNNs, janelas de processo e híbrido com refinamento.
- Modelos já treinados de atenção local, CNN multiescala, operador espectral e DINOv2 congelado com controle aleatório. Controles aprendidos com 768 máscaras e a mesma janela de treino ampliada, usando CNN de largura 16, CNN de largura 32 e operador espectral.
- Otimização física sem treino por margem convexa e pela perda de fabricação do projeto. Refinamento robusto com inicialização aprendida, portfólio com modelos ampliados, híbrido com múltiplos pontos de partida e execução adaptativa do refinamento.

A comparação física usa correção de dose por otimização e inclusão explícita de variações de processo, práticas descritas na literatura de proximidade e litografia inversa. [Otimização de dose EBL](https://orbit.dtu.dk/en/publications/dose-regularization-via-filtering-and-projection-an-open-source-c/) · [Otimização de litografia sob variação de processo](https://personal.hkust-gz.edu.cn/yuzhema/papers/C38-ICCAD2024-PV-ILT.pdf)

## Validação e confirmação

Treinar nas partições explícitas de `overall_protocol.py`. Selecionar checkpoints em 48 layouts de validação e políticas em outros 30 layouts. A triagem acontece antes da abertura dos conjuntos de confirmação. Levar os melhores por utilidade, fidelidade, robustez e velocidade, além dos representantes de cada família de métodos e dos baselines oficiais. A confirmação tem 80 máscaras com 32 condições e 40 máscaras com 20 condições mais severas. Inclui linhas, pontos, anéis, bowties e quatro motivos compostos. Excluir duplicatas pelo conteúdo da máscara sem consultar nenhuma pontuação. Medir transferência para PSFs Moffat e anisotrópica, ambas sintéticas. [Modelos de PSF em EBL](https://iopscience.iop.org/article/10.1088/1361-6528/aec1e7/meta)

Comparar as sementes 321 e 821 em par. A semente 1321 verifica a sensibilidade dos candidatos que entram na decisão. Os intervalos pareiam layouts e preservam a família e as condições compartilhadas. Relatar também IoU, Dice, distância de contorno, dose, latência e contornos ausentes nos splits oficiais. Executar as receitas v2.0 dos finalistas no gêmeo digital em layouts previamente fixados, com deriva e quantização comuns por par de métodos. Os resultados descrevem o simulador do desafio e o conjunto de candidatos avaliados.

## Ensaio adicional de transferência DINO

Após a confirmação dos finalistas, comparar o DINOv3 ViT-S/16 destilado em 224 e 128 pixels com o mesmo encoder aleatório em 224 pixels, o DINOv2 ViT-S/14 e seu controle aleatório. Usar o mesmo cabeçote convolucional, layouts de treino, validação física e sementes dos ensaios anteriores. Fixar os backbones e medir a inferência inteira, incluindo o encoder. O ensaio avalia se o pré-treino transfere informação útil para a predição de dose e se a redução de resolução preserva essa contribuição a um custo menor. [DINOv3 ViT-S/16](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m) · [Artigo DINOv3](https://arxiv.org/abs/2508.10104)

Comparar também com Multiscale CNN, Window search, Hybrid + window e Robust CNN. Usar 60 layouts com 24 processos e 30 layouts com 16 processos mais severos, todos distintos dos conjuntos da rodada principal. As cinco famílias e a regra de pontuação permanecem iguais. Gravar o ensaio em `results/overall_trial/dino_transfer` e conservar a confirmação principal. Reproduzir com `timm==1.0.27` e o arquivo `model.safetensors` da revisão `3bf4720a82ec2066db88137180ff1f83a675cef0` no caminho registrado pelo script. Executar `python overall_dino.py cache`, `python overall_dino.py train --seed 321`, `python overall_dino.py train --seed 821` e `python overall_dino.py score`.
