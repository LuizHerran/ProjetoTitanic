# 🚢 Desafio Kaggle Titanic

## 📌 Sobre o Projeto

Este projeto foi desenvolvido com o objetivo de aplicar conceitos de Machine Learning utilizando a base de dados clássica do Titanic disponibilizada no Kaggle.

O desafio consiste em prever quais passageiros sobreviveram ao naufrágio do Titanic com base em características como:

* Sexo
* Idade
* Classe social
* Valor da passagem
* Quantidade de familiares
* Local de embarque

---

## 🛠️ Tecnologias Utilizadas

### Linguagem

* Python

### Bibliotecas

* Pandas
* Matplotlib
* Scikit-learn

---

## 📂 Estrutura do Projeto

```bash
📁 projeto-titanic
 ├── train.csv
 ├── test.csv
 ├── main.py
 ├── submission.csv
 └── README.md
```

---

## 🔎 Etapas do Projeto

### 1. Análise Exploratória

Foi realizada análise inicial dos dados para:

* identificar valores ausentes;
* entender distribuições;
* analisar correlações;
* visualizar padrões relacionados à sobrevivência.

---

### 2. Pré-processamento

As principais etapas de tratamento de dados foram:

* preenchimento de valores ausentes;
* codificação de variáveis categóricas;
* remoção de colunas irrelevantes;
* alinhamento das colunas entre treino e teste.

---

### 3. Engenharia de Features

Foram criadas novas variáveis para melhorar o desempenho dos modelos:

* Tamanho da família;
* Passageiro sozinho;
* Faixas etárias;
* Faixas de tarifa.

---

### 4. Modelagem

Os seguintes modelos foram utilizados:

* Regressão Logística;
* Random Forest;
* Gradient Boosting.

A avaliação foi feita utilizando:

* Holdout (20%);
* Cross Validation (5-fold).

---

## 📊 Resultados

### Melhor desempenho interno

| Modelo        | Acurácia CV |
| ------------- | ----------- |
| Melhor Modelo | ~0.8316     |

### Resultado no Kaggle

| Plataforma          | Score   |
| ------------------- | ------- |
| Kaggle Public Score | ~0.7655 |

---

## ⚠️ Limitações

* Base de dados relativamente pequena;
* Possibilidade de overfitting;
* Pouca otimização de hiperparâmetros;
* Features simples;
* Não utilização de modelos mais avançados.

---

## ✅ Conclusão

O projeto permitiu aplicar na prática conceitos fundamentais de Ciência de Dados e Machine Learning, incluindo:

* análise exploratória;
* tratamento de dados;
* criação de features;
* treinamento de modelos;
* validação de resultados.

Os resultados demonstraram que atributos como sexo, idade e classe social possuem forte relação com a sobrevivência dos passageiros do Titanic.

---

## 🔗 Dataset

Dataset oficial do Kaggle:

[https://www.kaggle.com/competitions/titanic](https://www.kaggle.com/competitions/titanic)


