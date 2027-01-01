"""Classificador Perceptron simples — desafio da pós-graduação em IA Aplicada (IFG).

Implementa o Perceptron de Rosenblatt do zero, sem bibliotecas de IA:
apenas NumPy para os cálculos e Matplotlib para o gráfico.
"""

import numpy as np
import matplotlib.pyplot as plt


# Conjunto de treinamento: [x1, x2, d], sendo d a classe desejada (0 ou 1).
DADOS = np.array([
    [1, 1, 1],
    [2, 2, 1],
    [-3, 1, 0],
    [2, -2, 0],
], dtype=float)


def degrau(u):
    """Função de ativação degrau: retorna 1 se u >= 0 e 0 caso contrário."""
    return 1.0 if u >= 0 else 0.0


def adicionar_bias(X):
    """Adiciona uma coluna de 1s no início de X para representar o bias (w0)."""
    return np.hstack([np.ones((len(X), 1)), X])


def treinar_perceptron(X, d, taxa_aprendizado=0.1, max_epocas=100):
    """Treina o Perceptron e retorna o vetor de pesos final [w0, w1, w2]."""
    X_bias = adicionar_bias(X)
    w = np.zeros(X_bias.shape[1])  # pesos iniciais zerados

    print("=" * 65)
    print(f"  Pesos iniciais: w = {w}")
    print("=" * 65)

    for epoca in range(1, max_epocas + 1):
        erros_epoca = 0
        print(f"\n── Época {epoca} ──")

        for i, (xi, di) in enumerate(zip(X_bias, d), start=1):
            # Passo 1: combinação linear e saída do Perceptron.
            u = float(np.dot(w, xi))
            y = degrau(u)

            # Passo 2: cálculo do erro.
            erro = di - y

            # Passo 3: atualização dos pesos apenas quando há erro.
            if erro != 0:
                w_antes = w.copy()
                w = w + taxa_aprendizado * erro * xi
                erros_epoca += 1
                print(f"  [✗] Evento {i}: x={X[i - 1]}, d={int(di)}, "
                      f"u={u:.3f}, y={int(y)}, erro={int(erro)}")
                print(f"       w: {np.round(w_antes, 4)} → {np.round(w, 4)}")
            else:
                print(f"  [✓] Evento {i}: x={X[i - 1]}, d={int(di)}, "
                      f"u={u:.3f}, y={int(y)}, erro={int(erro)}")

        print(f"  Pesos ao fim da época: {np.round(w, 4)}")

        if erros_epoca == 0:
            print(f"\nConvergência na época {epoca}! Sem erros.")
            break
    else:
        print("\nLimite de épocas atingido sem convergência total.")

    return w


def validar(X, d, w):
    """Avalia o modelo treinado nos exemplos e exibe a acurácia."""
    X_bias = adicionar_bias(X)
    print("\n── Validação final ──")

    corretos = 0
    for i, (xi, di) in enumerate(zip(X_bias, d), start=1):
        y = degrau(np.dot(w, xi))
        acertou = y == di
        corretos += int(acertou)
        print(f"  [{'✓' if acertou else '✗'}] Evento {i}: "
              f"saída={int(y)}, esperado={int(di)}")

    print(f"\nAcurácia: {corretos}/{len(X)} = {100 * corretos / len(X):.0f}%")


def plotar_resultado(X, d, w, caminho="perceptron_resultado.png"):
    """Gera e salva o gráfico dos dados e da fronteira de decisão."""
    fig, ax = plt.subplots(figsize=(7, 6))

    estilos = {
        1: ("blue", "o", "Classe 1 (d=1)"),
        0: ("red", "s", "Classe 0 (d=0)"),
    }
    for classe, (cor, marcador, rotulo) in estilos.items():
        pontos = X[d == classe]
        ax.scatter(pontos[:, 0], pontos[:, 1], c=cor, marker=marcador,
                   s=120, zorder=5, edgecolors="black",
                   linewidths=0.8, label=rotulo)

    for i, (x1, x2) in enumerate(X, start=1):
        ax.annotate(f"  E{i}", (x1, x2), fontsize=9)

    # Fronteira de decisão: w1*x1 + w2*x2 + w0 = 0.
    w0, w1, w2 = w
    if abs(w2) > 1e-6:
        x1_range = np.linspace(-5, 5, 200)
        x2_fronteira = -(w1 * x1_range + w0) / w2
        ax.plot(x1_range, x2_fronteira, "g-", linewidth=2,
                label="Fronteira de decisão")

    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_xlabel("x1", fontsize=12)
    ax.set_ylabel("x2", fontsize=12)
    ax.set_title("Perceptron — Classificação dos eventos",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()


def main():
    """Executa treinamento, validação e geração do gráfico."""
    X = DADOS[:, :2]
    d = DADOS[:, 2]

    w = treinar_perceptron(X, d, taxa_aprendizado=0.1)

    w0, w1, w2 = w
    print(f"\nPesos finais → bias (w0)={w0:.4f}, w1={w1:.4f}, w2={w2:.4f}")
    print(f"Fronteira de decisão: {w1:.4f}·x1 + {w2:.4f}·x2 + {w0:.4f} = 0")

    validar(X, d, w)
    plotar_resultado(X, d, w)
    print("Gráfico salvo em 'perceptron_resultado.png'!")


if __name__ == "__main__":
    main()
