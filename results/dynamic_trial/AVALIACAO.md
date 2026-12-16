# Seleção dinâmica da receita TwinLitho

**No gêmeo digital, a prévia das duas receitas escolheu a Robust CNN em 119 de 240 casos e atingiu IoU médio de 0,867.** A `Robust CNN` fixa atingiu 0,854 e o `Hybrid + window` fixo, 0,836. O ganho estimado foi de 0,012 frente à CNN fixa, com IC pareado de 95% de 0,003 a 0,022, e de 0,030 frente ao híbrido, com intervalo de 0,019 a 0,043.

## Seleção com medições anteriores à escrita

O protótipo prepara a dose e a receita quantizada de cada método. Com a deriva estimada pelos fiduciais, projeta a dose entregue e pontua a geometria desenvolvida em cinco cenários em torno das estimativas de dose efetiva e espalhamento. O escore combina 60% da média e 40% do pior caso desses cinco cenários. A CNN é escolhida quando sua vantagem prevista é de pelo menos 0,01. Esse limiar foi fixado antes do segundo ensaio virtual. A trajetória real simulada e os parâmetros reais de processo entram apenas na avaliação final.

| Método | IoU entregue | p10 entregue | Mediana de planejamento em CPU |
| --- | ---: | ---: | ---: |
| Hybrid + window | 0,836 | 0,693 | 128 ms |
| Robust CNN | 0,854 | 0,718 | 81 ms |
| Troca por limiar de dose e espalhamento | 0,848 | 0,717 | 106 ms |
| Seleção pela receita prevista | **0,867** | **0,732** | 220 ms |

O teste cruzou 12 layouts com 10 condições e duas sementes de treino. O bootstrap pareado reamostrou layouts dentro das famílias e condições dentro dos regimes, com as sementes fixas. Todos os métodos usaram o mesmo rastreamento por fiduciais e a mesma compensação. O tempo de planejamento inclui a geração da dose, a preparação das receitas quantizadas e, para a seleção, as duas prévias. [Resultados por condição](forecast_pairs.csv) · [Resumo](forecast_summary.csv)

## Quando um limiar simples ajuda

O primeiro ensaio calibrava um limiar em 40 layouts e o confirmava em outros 80. Com ruído de medição padrão, a combinação de dose efetiva, espalhamento e deriva aumentou o p10 sob estresse de 0,066 para 0,140 e reduziu a inferência média de 44,7 para 19,5 ms. O ganho médio de IoU foi de apenas 0,003, com intervalo de −0,003 a +0,008. Quando o ruído dobrou, o IoU médio caiu para 0,633, frente a 0,638 do híbrido fixo. No primeiro teste de escrita virtual, o limiar baseado em dose e espalhamento também ficou atrás das opções fixas. [Confirmação](summary.csv) · [Primeiro teste virtual](virtual_summary.csv)

## Uso no desafio e no equipamento

O simulador com pré-calibração sustenta a seleção pela receita prevista como modo opcional do gêmeo digital. A validação em SEM/STEM físico depende da qualidade das estimativas de deriva e espalhamento, da calibração de dose efetiva e do custo de calcular dois planos. Marcadores permitem medir deriva e a rotina de corrente mede a contribuição do feixe para a dose. A calibração do resist e do espalhamento exige caracterização do processo. [Rotinas de calibração de escrita EBL](https://ebeam.wnf.uw.edu/ebeamweb/doc/exp/exp/paths.html)

O benchmark principal fornece entradas nominais também no split com perturbação. Para a entrega, manter o mapa do `Hybrid + window` nesse protocolo e usar o seletor como demonstração da extensão v2.0. Sem medições válidas, o seletor por limiar recai no híbrido. [Enunciado do TwinLitho](https://github.com/KenanElibol/TwinLitho/blob/4c700ebe5be15c9183bb29e1906d1e61eaaa2b5f/docs/CHALLENGE.md)

Para repetir as medições a partir de `TwinLitho_Hackathon`, com os checkpoints locais da rodada anterior:

```powershell
python dynamic_trial.py
python dynamic_trial.py --forecast
```
