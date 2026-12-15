"""Inserção dos dados do Risco Sistêmico no SQL Server
Gabriel Pires GRC/GR - 01/12/2023

Esse script tem como função inserir os valores de probabilidade do modelo de Risco Sistêmico
assim como as variáveis mais importantes para a modelagem.

"""

import pandas as pd
import sqlite3
import pyodbc # type: ignore
from datetime import date

class InsereSQL:
    """Classe responsável por ler os arquivos (.xlsx) e inserir no SQL Server
    
    Methods
    -------
    dados_sistemico
        Leitura e inserção dos dados no SQL Server
    """
    
    def __init__(self):
        self.sistemico_path = f'../data/final/risco_sistemico_excel-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx'
        self.variaveis_path = f'../reports/modelo_final/risco_sistemico_variaveis-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx'
        
        
    def dados_sistemico(self):
        """Função que realiza a leitura e inserção dos dados no SQL Server
        """
        # Iniciando conexão com o SQL Server
        cnxn = pyodbc.connect(r'Driver=SQL Server;Server=CLSQL19PKGDES\PKGDES;Database=DIAFGRDEV;Trusted_Connection=yes;')
        cursor = cnxn.cursor()

        # Inserindo dados no SQL Server
        print('##############################')
        print('Inserindo dados no SQL Server!')
        print('##############################')
        
        print('\nIniciando inserção dos dados do Risco Sistêmico...')
        cursor.execute("DELETE FROM RISCO.rm_risco_sistemico")
        df_risco_sistemico = pd.read_excel(self.sistemico_path)
        for index, row in df_risco_sistemico.iterrows():
            cursor.execute("INSERT INTO RISCO.rm_risco_sistemico (Data,Probabilidade) values(?,?)", row.Data, row.Probabilidade)
        cnxn.commit()
        print('Valores inseridos com sucesso!')

        print('\nIniciando inserção dos dados das Variáveis...')
        cursor.execute("DELETE FROM RISCO.rm_risco_sistemico_variavel")
        df_variaveis = pd.read_excel(self.variaveis_path)
        for index, row in df_variaveis.iterrows():
            cursor.execute("INSERT INTO RISCO.rm_risco_sistemico_variavel (Data,Variavel,Erro) values(?,?,?)", row.Data, row.Variaveis, row.Erro)
        cnxn.commit()
        print('\nValores inseridos com sucesso!')
        print('##############################')
        print('Encerrando conexão!')
        print('##############################')

        # Finalizando conexão
        cursor.close()