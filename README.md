# Perceptron Simples — Desafio IFG

Implementação de um Perceptron de Rosenblatt do zero, sem bibliotecas de IA,
para o desafio da pós-graduação em IA Aplicada do IFG. Usa apenas **NumPy**
(cálculos) e **Matplotlib** (gráfico).

## Enunciado (resumo)

Dado o conjunto de exemplos abaixo, encontrar um vetor de pesos `w` que
classifique corretamente as duas classes usando a regra de atualização do
Perceptron, apresentando os exemplos um a um até a convergência.

| Evento | x1 | x2 | d |
|:------:|:--:|:--:|:-:|
| 1 | 1 | 1 | 1 |
| 2 | 2 | 2 | 1 |
| 3 | -3 | 1 | 0 |
| 4 | 2 | -2 | 0 |

*Atividade proposta na pós-graduação em IA Aplicada do IFG.*

## Como funciona

- **Entrada com bias:** cada amostra vira `[1, x1, x2]` e os pesos são `w = [w0, w1, w2]`.
- **Ativação:** combinação linear `u = w · x`; a saída é `y = degrau(u)`, com `degrau(u) = 1` para `u >= 0` e `0` caso contrário.
- **Erro:** `erro = d - y`.
- **Atualização:** regra do Perceptron `w ← w + η · erro · x`, com taxa de aprendizado `η = 0,1`.
- **Convergência:** o treinamento termina quando uma época inteira não tem erros (ou após 100 épocas).

## Estrutura do código (`desafio.py`)

- `degrau`: função de ativação.
- `adicionar_bias`: insere a coluna de 1s.
- `treinar_perceptron`: laço de épocas, previsão, erro e atualização dos pesos.
- `validar`: calcula a acurácia nos dados de treino.
- `plotar_resultado`: salva o gráfico com os pontos e a fronteira de decisão.
- `main`: organiza o fluxo e imprime os resultados.

## Como executar

Requisitos: Python 3, `numpy` e `matplotlib`.

```bash
pip install numpy matplotlib
python desafio.py
```

Saídas: log de treinamento no terminal e o gráfico `perceptron_resultado.png`.

## Resultado

O algoritmo converge na **época 2**, com pesos finais

`w0 = -0,2`, `w1 = 0,1`, `w2 = 0,1`

e fronteira de decisão `0,1·x1 + 0,1·x2 - 0,2 = 0` (ou `x1 + x2 = 2`),
atingindo **4/4 acertos (100%)**.

> Observação: o Evento 1 `(1, 1)` fica exatamente sobre a fronteira (`u = 0`)
> e é classificado como classe 1 porque a função degrau considera `u >= 0`.

![Resultado do treinamento: pontos das duas classes e fronteira de decisão](perceptron_resultado.png)

## Glossário

- **Perceptron:** modelo simples de neurônio artificial que classifica entradas em duas classes.
- **Peso (`w`):** valor ajustado durante o treinamento que indica a importância de cada entrada.
- **Bias (`w0`):** termo de ajuste que desloca a fronteira de decisão; aqui é representado por uma entrada fixa igual a 1.
- **Combinação linear (`u`):** soma ponderada das entradas pelos pesos: `u = w0 + w1·x1 + w2·x2`.
- **Função de ativação (degrau):** converte `u` em uma saída binária (0 ou 1).
- **Época:** uma passagem completa por todos os exemplos de treinamento.
- **Taxa de aprendizado (`η`):** controla o tamanho do ajuste feito nos pesos a cada erro.
- **Convergência:** momento em que o modelo acerta todos os exemplos e não precisa mais ajustar os pesos.
- **Fronteira de decisão:** reta que separa as regiões classificadas como classe 0 e classe 1.
- **Acurácia:** proporção de acertos do modelo em relação ao total de exemplos.
- **Erro (`d - y`):** diferença entre a resposta desejada (`d`) e a saída calculada (`y`).
