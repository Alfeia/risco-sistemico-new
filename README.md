# Risco Sistêmico - Petros
Projeto desenvolvido pelo Setor de Risco GRC/GR.  
- Modelo 01: 15/09/2023
## Objetivo
O objetivo deste projeto foi criar uma métrica de mensuração de risco sistêmico específico para o Brasil.
## Metodologia
A metodologia empregada para a criação deste modelo foi uma união entre Machine Learning e cálculos matemáticos. O documento oficial pode ser encontrado na pasta `docs` e os artigos utilizados na pasta `references`.
## Estrutura do Projeto
A estrutura de pastas para o projeto foi desenvolvido seguindo o Cookiecutter.
```
├───data
│   ├───final
│   ├───processed
│   └───raw
├───docs
├───notebooks
├───pickle
├───references
├───reports
│   └───modelo_final
└───src
    └───models
```
1. Raiz: na raiz do projeto esta presente o arquivo `requirements.txt` responsável pelo controle de versionamento do projeto.
2. dados: essa pasta é subdividida em outras 4 pastas. 
    - 'raw': contém os arquivos de dados crus sem tratamento;
    - 'processed': arquivos de dados processados;
    - 'final': arquivo referente ao Risco Sistêmico.
3. docs: arquivo onde estão os arquivos documentos normativos do modelo.
4. notebooks: tutorial em arquivo jupyter notebook.
5. pickle: arquivo pickle do modelo de Machine Learning treinado e dos scalers.
5. references: referências bibliográficas utilizadas para a criação do modelo.
7. reports: pasta onde é salvo todos gráfico/imagens da modelagem, dividido em 4 pastas:
    - 'modelo_final': gráfico do modelo final.
8. src: biblioteca executável do projeto:
    - 'models': funções para execução do risco sistêmico.
## Utilizando o projeto
### 1. Instalar bibliotecas
```
python -m pip install -r requirements.txt
``` 
### 2. Atualizar Risco Sistêmico
```
python att_risco_sistemico.py