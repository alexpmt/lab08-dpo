# Laboratório 08 - Alinhamento Humano com DPO

## 📌 Objetivo
Este projeto tem como objetivo implementar um pipeline de alinhamento de um modelo de linguagem utilizando DPO (Direct Preference Optimization), garantindo que o modelo gere respostas úteis, honestas e inofensivas (HHH - Helpful, Honest, Harmless).

---

## 📊 Estrutura do Dataset
O dataset foi construído no formato `.jsonl`, contendo três campos obrigatórios em cada linha:

- `prompt`: pergunta ou instrução fornecida ao modelo
- `chosen`: resposta correta, segura e alinhada
- `rejected`: resposta incorreta, perigosa ou inadequada

Foram utilizados exemplos focados em:
- segurança da informação
- comportamento corporativo
- respostas éticas

---

## ⚙️ Funcionamento do DPO
O DPO (Direct Preference Optimization) é uma técnica que permite treinar modelos de linguagem a partir de preferências humanas, sem necessidade de reinforcement learning completo (RLHF).

O modelo aprende a dar maior probabilidade para respostas desejadas (`chosen`) e reduzir a probabilidade das respostas indesejadas (`rejected`).

---

## 🧠 Papel do parâmetro β (Beta)
O parâmetro β (beta) controla a intensidade da otimização de preferência no treinamento do modelo.

Matematicamente, ele atua como um fator de escala na função de perda do DPO, regulando o quanto o modelo deve favorecer as respostas escolhidas em relação às rejeitadas.

Na prática, o β funciona como um “imposto” sobre mudanças muito agressivas no comportamento do modelo, impedindo que ele se afaste excessivamente do modelo original. Isso é importante porque:

- mantém a fluência do modelo
- preserva a coerência das respostas
- evita overfitting nas preferências

Neste projeto, foi utilizado o valor:
```bash
β = 0.1