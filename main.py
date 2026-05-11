# PROJETO TITANIC - PREVISÃO DE SOBREVIVÊNCIA

import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

#Carrega os arquivos de treino e teste do Titanic.
def carregar_dados():

    train = pd.read_csv('train.csv')
    test  = pd.read_csv('test.csv')

    print("\n* - ESTRUTURA DOS DADOS")
    print("=" * 30)
    print(f"\n  Treino : {train.shape[0]} linhas x {train.shape[1]} colunas") # essa linha mostra o numero de linhas e colunas do dataframe de treino
    print(f"  Teste  : {test.shape[0]} linhas x {test.shape[1]} colunas") # essa linha mostra o numero de linhas e colunas do dataframe de teste

    print("\n- Amostra dos dados de treino:")
    print(f'{train.head(5).to_string()}') # somente mostra quais as primeiras linhas do dataframe do treino

    print("\n- Contador de ausentes:")
    info = pd.DataFrame({
        '% de Ausentes' : (train.isnull().mean() * 100).round(1),
        'ausentes'      : train.isnull().sum(),
        'Total'         : train.notnull().sum() + train.isnull().sum()
    })
    print(f'{info.to_string()}')

    print("\n- Estatisticas:")
    descricao = train.describe()
    print(f"Maior idade: {descricao.loc['max', 'Age']}")
    print(f"Menor idade: {descricao.loc['min', 'Age']}")
    print(f"Média das idades: {descricao.loc['mean', 'Age']:.2f}")
    print(f"Maior tarifa paga: {descricao.loc['max', 'Fare']:.2f}")
    print(f"Menor tarifa paga: {descricao.loc['min', 'Fare']:.2f}")
    print(f"Media da tarifa: {descricao.loc['mean', 'Fare']:.2f}")
    return train, test

#Realiza uma analise explorando os dados de treino e imprimindo para visualização antes do machine learning.
def analise_exploratoria(df):

    print(f"\n* - ANALISE EXPLORATORIA DO TREINO")
    print("=" * 40)

    taxa_geral = df['Survived'].mean()
    print(f"\n  Taxa geral de sobreviventes de : {taxa_geral:.1%}")

    fig = plt.figure(figsize=(13, 10))
    gs = fig.add_gridspec(2, 2)

    fig.suptitle(f"Analise Exploratoria", fontsize=15, fontweight='bold')
    ax1 = fig.add_subplot(gs[0, 0])

    # Analise 1: Sobrevivencia por Sexo
    sobrev_sexo = df.groupby('Sex')['Survived'].mean()
    sobrev_sexo.plot(kind='bar', ax=ax1, color=["#FF6CF8", "#776DFF"], edgecolor='black')
    ax1.set_title("Taxa de Sobrevivencia por Sexo", fontweight='bold')
    ax1.set_ylabel("Taxa de Sobrevivencia")
    ax1.set_ylim(0, 1)
    ax1.set_xticklabels(['Feminino', 'Masculino'], rotation=0)
    for p in ax1.patches:
        ax1.annotate(f'{p.get_height():.1%}',
                     (p.get_x() + p.get_width() / 2, p.get_height() + 0.02),
                     ha='center', fontsize=11)

    print("\n  [Analise 1 - Sobrevivencia por Sexo]")
    print(f"   Mulheres: {sobrev_sexo['female']:.1%}  |  Homens: {sobrev_sexo['male']:.1%}")

    if sobrev_sexo['female'] > sobrev_sexo['male']:
        distancia = sobrev_sexo['female'] - sobrev_sexo['male']
        print(f"   - Mulheres tiveram uma taxa de sobrevivencia de {distancia:.1%} maior que a dos homens")
    else:    
        print(f"   - Homens tiveram uma taxa de sobrevivencia de {distancia:.1%} maior que a das mulheres")

    
    #Analise 2: Sobrevivencia por Classe 
    ax2 = fig.add_subplot(gs[0, 1])
    sobrev_classe = df.groupby('Pclass')['Survived'].mean()
    sobrev_classe.plot(kind='bar', ax=ax2, color=['#55A868', '#C44E52', '#8172B2'], edgecolor='black')
    ax2.set_title("Taxa de Sobrevivencia por Classe", fontweight='bold')
    ax2.set_ylabel("Taxa de Sobrevivencia")
    ax2.set_ylim(0, 1)
    ax2.set_xticklabels(['1º Classe', '2º Classe', '3º Classe'], rotation=0)
    for p in ax2.patches:
        ax2.annotate(f'{p.get_height():.1%}',
                     (p.get_x() + p.get_width() / 2, p.get_height() + 0.02),
                     ha='center', fontsize=11)

    print("\n  [Analise 2 - Taxa de sobrevivencia por Classe Socioeconomica]")
    for cls, taxa in sobrev_classe.items():
        print(f"  - {cls}º Classe: {taxa:.1%}")
    
    #Analise 3: Media de idade dos sobreviventes e não sobreviventes
    ax3 = fig.add_subplot(gs[1, :])
    df[df['Survived'] == 0]['Age'].dropna().plot(
        kind='hist', ax=ax3, bins=20, alpha=0.6, color='#C44E52', label='Nao sobreviveu')
    df[df['Survived'] == 1]['Age'].dropna().plot(
        kind='hist', ax=ax3, bins=20, alpha=0.6, color='#55A868', label='Sobreviveu')
    ax3.set_title("Sobrevivencia por idade", fontweight='bold')
    ax3.set_xlabel("Idade")
    ax3.set_ylabel("Frequencia")
    ax3.legend()

    idade_nao = df[df['Survived'] == 0]['Age'].mean()
    idade_sim = df[df['Survived'] == 1]['Age'].mean()
    print("\n  [Analise 3 - Distribuicao de Idade]")
    print(f"  Mediana de idade:\n  - Sobreviveu: {idade_sim:.1f} anos\n  - Nao sobreviveu: {idade_nao:.1f} anos")

    plt.tight_layout()
    plt.savefig('Analises_Titanic.png', dpi=120, bbox_inches='tight')
    plt.show()
    print("  Grafico salvo em 'Analises_Titanic.png'")

#Trata valores ausentes e os preenche.
def preprocessar_dados(train, test):

    print("\n* - TRATANDO VALORES AUSENTES")
    print("=" * 30)

    combina = [train, test]

    # Mediana de idade por sexo e classe (imputacao mais precisa)
    for df in combina:
        #Puxa a média de idade de cada sexo
        media_feminina = df[df['Sex'] == 'female']['Age'].mean()
        media_masculina = df[df['Sex'] == 'male']['Age'].mean()

        #Para cada valor nulo de cada sexo atribui a media de cada um.
        df.loc[df['Sex'] == 'female', 'Age'] = (df.loc[df['Sex'] == 'female', 'Age'].fillna(media_feminina))
        df.loc[df['Sex'] == 'male', 'Age'] = (df.loc[df['Sex'] == 'male', 'Age'].fillna(media_masculina))
    print(" - Idade preenchida com media por sexo")

    #Fare: mediana por Pclass
    for df in combina:
        mediana_fare = df.groupby('Pclass')['Fare'].transform('median')
        df['Fare'] = df['Fare'].fillna(mediana_fare)
    print(" - Fatura preenchida com mediana das classe")

    #Embarked: moda
    moda_emb = train['Embarked'].mode()[0]
    for df in combina:
        df['Embarked'] = df['Embarked'].fillna(moda_emb)
    print(" - Embarque preenchido com maior frequencia de local de embarque")

    #Contador de Cabines
    for df in combina:
        df['TemCabine'] = df['Cabin'].notnull().astype(int)
    return train, test

#Prepara os dados para o machine learning.
def preparar_features(train, test):
 
    print("\n* - PREPARANDO FEATURES PREPARADAS PARA MACHINE LEARNING")
    print("=" * 50)

    combina = [train, test]
    for df in combina:
        # Tamanho da familia
        df['TamanhoFamilia'] = df['SibSp'] + df['Parch'] + 1
        df['Sozinho']    = (df['TamanhoFamilia'] == 1).astype(int)
        

        # Separa os dados em Faixas de tarifa e idade
        df['FaixadaTarifa'] = pd.qcut(df['Fare'], 4, labels=False)
        df['FaixadeIdade']  = pd.cut(df['Age'],
                                bins=[0, 12, 18, 35, 60, 100],
                                labels=[0, 1, 2, 3, 4])
    print("  - Tamanho das familias calculados")
    print("  - Faixas de tarifa e idade criadas")

    # Codifica variaveis categoricas (Sexo e Embarque) usando LabelEncoder
    codificador = LabelEncoder()
    for df in combina:
        df['SexoBinario']      = codificador.fit_transform(df['Sex'])
        df['EmbarqueBinario'] = codificador.fit_transform(df['Embarked'])
    print("  - Tratamento de Sexo e Embarque feitos")

    FEATURES = [
        'Pclass', 'SexoBinario', 'Age', 'SibSp', 'Parch', 'Fare', 'EmbarqueBinario', 'TemCabine', 'TamanhoFamilia', 'Sozinho',
        'FaixadaTarifa', 'FaixadeIdade']
    
    #X e Y são todas categorias listadas a cima em float
    X      = train[FEATURES].astype(float)
    y      = train['Survived']
    X_test = test[FEATURES].astype(float)
    return X, y, X_test, FEATURES

#Realiza o treino e a avaliação dos modelos usando validação cruzada interna, e imprime os resultados.
def treinar(X, y):

    print("\n* - MODELOS INICIANDO TREINO")
    print("=" * 40)

    # Realiza a validação cruzada, rodando cada modelo 5 vezes
    # e usando apenas validação cruzada interna para avaliação.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    modelos = {
        "Regressao Logistica (referencia)" : LogisticRegression(random_state=42),
        "Random Forest (principal)"        : RandomForestClassifier(min_samples_leaf=2, random_state=42),
    }

    resultados = {}
    melhor_nome = None
    melhor_score = 0

    for nome, modelo in modelos.items():
        scores_cv = cross_val_score(modelo, X, y, cv=cv, scoring='accuracy')
        media_cv = scores_cv.mean()
        std_cv = scores_cv.std()

        resultados[nome] = {
            'modelo'  : modelo,
            'cv_mean' : media_cv,
            'cv_std'  : std_cv,
        }
        if media_cv > melhor_score:
            melhor_score = media_cv
            melhor_nome = nome
    
    print("  - Modelos de Regressão e Random Forest treinados.")
    print("  - Modelos avaliados com avaliação cruzada.")
    melhor = resultados[melhor_nome]

    # Importancia de features (Random Forest)
    modelo_rf = RandomForestClassifier(min_samples_leaf=2, random_state=42)
    modelo_rf.fit(X, y)
    importancias = pd.Series(
        modelo_rf.feature_importances_, index=X.columns
    ).sort_values(ascending=True)
    print("  - Importancia das features calculada usando Random Forest.")

    fig, ax = plt.subplots(figsize=(7, 5))
    importancias.plot(kind='barh', ax=ax, color='steelblue', edgecolor='black')
    ax.set_title("Importancia das Features - Random Forest", fontweight='bold')
    ax.set_xlabel("Importancia")
    ax.set_xlim(0, 0.35)
    plt.tight_layout()
    plt.savefig('Features_importantes.png', dpi=120, bbox_inches='tight')
    plt.show()
    print("  Grafico de importancia de dados salvos em 'Features_importantes.png'")

    # Retreinar melhor modelo em TODO o treino
    melhor['modelo'].fit(X, y)
    return melhor['modelo'], melhor_nome, resultados

# 6. GERAR ARQUIVO DE SUBMISSAO
def gerar_submissao(modelo, X_test, test_df):
   
    predicoes = modelo.predict(X_test)
    submission = pd.DataFrame({
        'PassengerId': test_df['PassengerId'],
        'Survived'   : predicoes.astype(int)
    })

    submission.to_csv('submissao.csv', index=False)

    print("\n* - ARQUIVO DE SUBMISSAO")
    print("=" * 30)
    print(f"  - Total de predicoes : {len(submission)}")
    print(f"  - Sobreviveram   : {submission['Survived'].sum()} ({submission['Survived'].mean():.1%})")
    print(f"  - Nao sobreviveram: {(submission['Survived'] == 0).sum()} ({(submission['Survived'] == 0).mean():.1%})")
    print("  Arquivo 'submissao.csv' gerado com sucesso!")
    return submission

#Compara os resuldo
def comparar_resultados(resultados, melhor_nome):
    # 7 COMPARACAO: VALIDACAO INTERNA
    print("\n* - VALIDACAO INTERNA")
    print("=" * 50)

    print()
    print(f"  {'Modelo':<35} {'CV mean':>9} {'CV std':>8}")
    print("  " + "-" * 55)
    for nome, r in resultados.items():
        marcador = " <- melhor" if nome == melhor_nome else ""
        print(f"  {nome:<35} {r['cv_mean']:>9.4f} {r['cv_std']:>8.4f}{marcador}")

    melhor_cv = resultados[melhor_nome]['cv_mean']

# MAIN
def main():
    # -- Opcional: preencha com o score obtido no Kaggle --
    SCORE_PLATAFORMA = None  # ex.: 0.7799

    # 1. Carregar e documentar dados
    train, test = carregar_dados()

    # 2. Analise exploratoria
    analise_exploratoria(train)
    
    # 3. Tratar valores ausentes
    train, test = preprocessar_dados(train, test)

    # 4. Preparar features
    X, y, X_test, _ = preparar_features(train, test)

    # 5. Treinar e avaliar modelos
    melhor_modelo, melhor_nome, resultados = treinar(X, y)

    # 6. Gerar submissao
    gerar_submissao(melhor_modelo, X_test, test)

    # 7. Comparar validacao interna com plataforma
    comparar_resultados(resultados, melhor_nome)

    print("\n - PIPELINE CONCLUIDO COM SUCESSO")
    print("=" * 55)

main()
