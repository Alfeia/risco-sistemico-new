"""Extração de dados e criação da base para Risco Sistêmico
Gabriel Pires GRC/GR - 01/12/2023

Esse script é responsável por carregar os dados do Ibovespa mensal e da base de Recessão Brasileira.
A atualização desses arquivos AINDA é feita de forma manual, sendo necessário inserir os valores dos próximos meses
de maneira manual. Os dados do Ibovespa são retirados do COMDINHEIRO.
A segunda parte do script extrai os dados do Banco Central Brasileiro (BCB) através da API do mesmo.

O script realiza 3 salvamentos diferentes em excel (.xlsx): 
    - O primeiro do merge dos dados do IBOV + RECESSÃO;
    - O segundo dos dados do BCB extraídos;
    - O terceiro sendo a base final utilizada no modelo do Risco Sistêmico.
    
A utilização deste módulo é diretamente na função final:
    `BancoDados(data).cria_base()`
    
    Attributes
    ----------
    data : str
        data final desejada para a extração dos dados, seguir o modelo -> ANO-MES-01
"""

import pandas as pd
from bcb import sgs
from datetime import datetime
import warnings
warnings.filterwarnings("ignore", message=".*The 'nopython' keyword.*")

class DadosExcel:
    """Classe responsável por carregar os arquivos excel do Ibovespa e da Recessão Brasil.
    
    Attributes
    ----------
    ibov_path : str
        caminho do arquivo excel com os dados do Ibovespa mensal
    recessao_path : str
        caminho do arquivo excel com os dados da recessão brasileira
    df : dataframe
        dataframe com o merge dos excel
        
    Methods
    -------
    _carrega_dados_excel
        Carrega os arquivos excel
    _tratamento_dados_excel
        Realiza merge entre os arquivos e salva em um excel 
    """
    def __init__(self):
        self.ibov_path = r"F:\DADOS\GRC\Gestão de Riscos\0. Apartir de 2018\1. Equipe\20. Gabriel Pires\Risco Sistêmico\Modelo Risco Sistêmico\data\raw\ibov.xlsx"
        self.recessao_path = r"F:\DADOS\GRC\Gestão de Riscos\0. Apartir de 2018\1. Equipe\20. Gabriel Pires\Risco Sistêmico\Modelo Risco Sistêmico\data\raw\recessao_br.xlsx"
        self.df = None
        self.export_driveF = r'F:\DADOS\GRC\Gestão de Riscos\0. Apartir de 2018\1. Equipe\20. Gabriel Pires\Risco Sistêmico\Modelo Risco Sistêmico\data\\'

        print('Iniciando Carregamento de dados do Excel...')

    def _carrega_dados_excel(self):
        """Carregamento dos arquivos em excel.
        """
        try:
            self.ibov = pd.read_excel(self.ibov_path)
            self.recessao = pd.read_excel(self.recessao_path)
            print('Arquivos Excel carregados com sucesso!')
        except:
            print('Erro ao carregar os arquivos Excel!')
            
    def _tratamento_dados_excel(self):
        """União dos arquivos excel carregados.

        Returns:
            dataframe: dataframe final unido.
        """
        if self.ibov is not None:
            try:
                self.df = pd.merge(self.recessao, 
                                   self.ibov, how='left', 
                                   on='Data').dropna()
                self.df.to_excel('../data/processed/excel_tratado-{data_hoje}.xlsx'.format(data_hoje = datetime.now().strftime("%Y-%m-%d")))
                self.df.to_excel(self.export_driveF +'processed\\excel_tratado-{data_hoje}.xlsx'.format(data_hoje = datetime.now().strftime("%Y-%m-%d")))
                print('Dados Excel tratados com sucesso!')
                return self.df
            except:
                print('Erro ao tratar os dados Excel!')
                
class DadosBCB:
    """Extração dos dados do Banco Central do Brasil (BCB).
    
    Attributes
    ----------
    data : str
        data limite para segmentação do arquivo gerado através da API do BCB
    df_bcbc : dataframe
        dataframe com os dados extraídos da API do BCB
        
    Methods
    -------
    _carrega_dados_bcb
        extrai os dados diretamente da Api do BCB
    _tratamento_dados_bcb
        realiza filtragem final de data e salva em excel
    """
    def __init__(self, data):
        self.data = data
        self.df_bcb = None
        self.export_driveF = r'F:\DADOS\GRC\Gestão de Riscos\0. Apartir de 2018\1. Equipe\20. Gabriel Pires\Risco Sistêmico\Modelo Risco Sistêmico\data\\'
        print('Iniciando Carregamento de dados do BCB...')

    def _carrega_dados_bcb(self):
        """Extração direta, via API, dos dados do BCB. 
        """
        while self.df_bcb is None:
            try:
                self.df_bcb = sgs.get({'PIB (R$)': 4380, 'Venda autoveiculos': 1378, 'Consumo Energia Total': 1406, 'IGP-M': 189,
                                            'IPC-Br': 191, 'IPA-DI': 225, 'IPCA': 433, 'IPCA Alimentação e Bebidas': 1635, 'IPCA Habitacao': 1636, 
                                            'IPCA Artigos de residencia': 1637, 'IPCA Vestuario': 1638, 'IPCA Transportes': 1639, 'IPCA Comuniacao': 1640, 
                                            'IPCA Saude': 1641, 'IPCA Despesas': 1642, 'IPCA Educacao': 1643, 'IPCA 15': 7478, 'IPC-FIPE': 193,
                                            'IGP-DI': 190, 'IGP-10': 7447, 'INPC': 188, 'SELIC mes': 4390, 'CDI mes': 4391, 'NCC': 192,
                                            'IPC-Br Nucleo': 4467, 'IPCA EX0': 11427, 'IPCA EX1': 16121, 'IPCA dupla ponderacao': 16122,
                                            'IPCA media aparada suavizada': 4466, 'TJLP': 256, 'Base monetaria (mededia du mes)': 1785,
                                            'Deposito em poupanca': 1835, 'Emprestimos mensal': 23063, 'Salario minimo': 1619,
                                            'Capaciade instalada industrica transformacao': 28561, 'Indice commodities metal Brasil': 27576,
                                            'Producao de automoveis': 1374, 'Producao de caminhao': 1375, 'Producao de onibus': 1376,
                                            'Volume vendas varejo': 1455, 'Volume vendas varejo combustiveis e lubrificantes': 1483,
                                            'Voluma vendas varejo supermercado, prod aliment': 1496, 'Volume vendas varejo tecido': 1509,
                                            'Volume vendas varejo moveis eletro': 1522, 'Volume vendas varejo automoveis': 1548,
                                            'Venda automoveis': 1378, 'Consumo energia eletrica comercial': 1402,
                                            'Consumo energia eletrica residencial': 1403, 'Consumo energia eletrica industrial': 1404,
                                            'Consumo energia eletrica outros': 1405, 'NFSP total setor publico consolidado mensal': 4649,
                                            'NFSP total setor publico consolidado ano': 4792, 'NFSP total setor publico consolidado ano % pib': 5364,
                                            'Divida liquida setor publico consolidado total': 4003, 'Divida liquida setor publico consolidado interno': 4004,
                                            'Divida liquida setor publico consolidado externo': 4005, 'Divida liquida setor publico consolidado total %': 4513,
                                            'Divida liquida setor publico consolidado interno %': 4524, 'Divida liquida setor publico consolidado externo %': 4535})
                print('Dados BCB carregados com sucesso!')
            except:
                pass
        
    def _tratamento_dados_bcb(self):
        """Filtragem dos dados extraídos até a data limite selecionada. Salvamento do arquivo na pasta 'Projeto/dados/interim'.

        Returns:
            dataframe: dataframe final da filtragem.
        """
        self.df_bcb = self.df_bcb["2002-01-01": self.data]
        self.df_bcb.to_excel('../data/processed/bcb_tratado-{data_hoje}.xlsx'.format(data_hoje = datetime.now().strftime("%Y-%m-%d")))
        self.df_bcb.to_excel(self.export_driveF + 'processed\\bcb_tratado-{data_hoje}.xlsx'.format(data_hoje = datetime.now().strftime("%Y-%m-%d")))

        return self.df_bcb

class BancoDados:
    """Criação do Banco de Dados finais, através dos arquivos de excel e BCB.
    
    Attributes
    ----------
    data : str
        data limite para segmentação do arquivo
    dados_bcb : dataframe
        dataframe com os dados carregados do arquivo excel referente ao BCB
    dados_excel : dataframe
        dataframe com os dados carregados do arquivo excel referente ao Ibov e Recessão Br
    df_bcb : dataframe
        dataframe com os dados tratados do BCB
    df_excel : dataframe
        dataframe com os dados tratados do Ibov e Recessão Br
    df_final : dataframe
        dataframe final com os dados filtrados e em merge
        
    Methods
    -------
    _carrega_arquivos
        Carregamento dos arquivos em excel gerado pelas classes `DadosExcel` e `DadosBCB`
    _trata_dados
        Tratamento dos dados e salvamento em arquivo excel do dataframe resultante
    cria_base
        Função final responsável por executar todo o processo
    """
    def __init__(self, data):
        self.data = data
        self.dados_bcb = None
        self.dados_excel = None
        self.df_bcb = None
        self.df_excel = None
        self.df_final = None
        self.class_excel = DadosExcel()
        self.class_bcb = DadosBCB(self.data)
        self.export_driveF = r'F:\DADOS\GRC\Gestão de Riscos\0. Apartir de 2018\1. Equipe\20. Gabriel Pires\Risco Sistêmico\Modelo Risco Sistêmico\data\\'
        print('Iniciando Criação do Banco para o Risco Sistêmico...')
        
    def _carrega_arquivos(self):
        """Execução das duas classes para carregamento (DadosExcel) de excel e BCB (DadosBCB).
        """
        try:
            self.dados_excel = self.class_excel._carrega_dados_excel()
            self.df_excel = self.class_excel._tratamento_dados_excel()
        
            self.df_bcb = self.class_bcb._carrega_dados_bcb()
            self.df_bcb = self.class_bcb._tratamento_dados_bcb()
            print('Base criada com Sucesso!')
        except:
            print('Erro ao criar base. Repita o Procedimento!')
        
    def _trata_dados(self):
        """União dos dados extraídos.

        Returns:
            dataframe: dataframe final da união dos dados.
        """
        self.df_bcb = self.df_bcb["2002-01-01":self.data].fillna(self.df_bcb["2002-01-01":self.data].rolling(4,min_periods=1).mean())
        self.df_bcb.reset_index(inplace=True)
        
        self.df_final = pd.merge(self.df_excel, 
                                 self.df_bcb, 
                                 how='left', 
                                 right_on='Date', 
                                 left_on='Data').drop('Date', axis=1)
        self.df_final.dropna(inplace=True)
        self.df_final.to_excel('../data/processed/banco_dados-{data_hoje}.xlsx'.format(data_hoje = datetime.now().strftime("%Y-%m-%d")))
        self.df_final.to_excel(self.export_driveF +'processed\\banco_dados-{data_hoje}.xlsx'.format(data_hoje = datetime.now().strftime("%Y-%m-%d")))
        print('Processo finalizado e dados Salvos com Sucesso')
        return self.df_final
    
    def cria_base(self):
        self._carrega_arquivos()
        self._trata_dados()