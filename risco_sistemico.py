"""Atualização mensal do modelo de Risco Sistêmico
Gabriel Pires GRC/GR - 01/12/2023

Esse script é responsável por atualiza o risco sistêmico mensalmente, para isso ele utiliza os dados
gerados pelo módulo `extrai_dados`. A pipeline do processo é simples: primeiro ocorre a predição do
modelo de machine learning (Random Forest) através dos novos dados disponíveis, em seguida os indicadores
acessórios são calculados com os novos dados disponíveis, e por fim é realizado a ponderação entre
ambos e gerado o gráfico final (.html) e o arquivo final (.xlsx).

A utilização deste módulo se dá da seguinte forma:
    `RiscoSistemico(data_comeco, data_fim).roda_modelo(att_tudo, base_antiga)`

    Attributes
    ----------
    data_comeco : str
        data inicial desejada para a análise, seguir o modelo -> ANO-MES-01
    data_fim : str
        data inicial desejada para a análise, seguir o modelo -> ANO-MES-31
    att_tudo : str
        define se deve ser atualizado o último dados mais recente com os novos dados disponíveis
            tudo: atualiza todos os dados
            futuro: mantém a base anterior e atualiza o dado do mês à frente
    base_antiga : str
        seleciona a base de dados antiga
"""

import pandas as pd
import numpy as np
import pickle
import yfinance as yf
import scipy as sp
import numpy.linalg as la
import matplotlib.ticker as mtick
import matplotlib.pyplot as plt
import seaborn as sns
import plotly as plotly
import plotly.express as px
from datetime import date, datetime
from bcb import sgs
from dateutil import relativedelta
import matplotlib.transforms as mtransforms

# from explainerdashboard import ClassifierExplainer, ExplainerDashboard
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_curve, auc, classification_report
plt.style.use('bmh')

class RiscoSistemico:
    """Classe responsável por gerar o modelo do Risco Sistêmico
    
    Attributes
    ----------
    data_modelo : str
        data inicial desejada para a análise, seguir o modelo -> ANO-MES-01
    data_corte : str
        data inicial desejada para a análise, seguir o modelo -> ANO-MES-31
    arquivo_dados : str
        origem do arquivo que será utilizado para a predição do modelo de machine learning
    
    Methods
    -------
    _base_ml
        Criação da base atualizada para o modelo de machine learning
    _base_ml_concat
        Criação da base para o modelo de machine learning sem atualizar os dados passados
    _ml_predicao
        Predição da probabilidade do risco sistêmico
    _base_acessorio
        Criação da base para cálculo dos indicadores acessórios
    _calc_turb
        Cálculo do índice de turbulência
    _calc_ar
        Cálculo do índice de absorção
    _scala_acessorio
        Scalonamento dos resultados dos índices de turbulência e absorção
    _modelo_final
        Realiza a ponderação entre os três modelos, gerando o modelo final do risco sistêmico
    _plot_rs
        Cria o gráfico final do risco sistêmico e o salva (.html)
    _salva_excel
        Cria o arquivo final do risco sistêmico e o salva (.xlsx)
    roda_modelo
        Função responsável por executar todo processo
    """
    def __init__(self, data_modelo, data_corte):
        self.data_modelo = data_modelo
        self.data_corte = data_corte
        self.base_antiga = None
        self.prev_anterior = None
        self.arquivo_dados = 'banco_dados-{data_hoje}.xlsx'.format(data_hoje = datetime.now().strftime("%Y-%m-%d"))
        # self.arquivo_dados = 'banco_dados-2025-01-15.xlsx'
        self.data = None
        self.X = None
        self.X_train = None
        self.X_test = None
        self.y = None
        self.y_train = None
        self.y_test = None
        self.modelo_rf = None
        self.df_plot = None
        self.df = None
        self.merge_final = None
        self.df_teste = None
        self.df_merged_resampled_ret = None
        self.df_turb = None
        self.plot_ar = None
        self.df_turb = None
        self.plot_ar = None
        self.teste_merge4 = None
        self.df_excel = None
        self.dados = None
        self.real_state = None
        self.caminho_driveF_data = r'F:\DADOS\GRC\Gestão de Riscos\0. Apartir de 2018\1. Equipe\20. Gabriel Pires\Risco Sistêmico\Modelo Risco Sistêmico\data'
        self.caminho_driveF_reports = r'F:\DADOS\GRC\Gestão de Riscos\0. Apartir de 2018\1. Equipe\20. Gabriel Pires\Risco Sistêmico\Modelo Risco Sistêmico\reports\modelo_final'

                
    def _base_ml(self):
        """Carregamento dos dados atualizados necessários para a utilização do modelo de machine learning.

        Returns
            dataframe : dataframes com os dados carregados
        """
        self.data = pd.read_excel(self.self.caminho_driveF_data + "\\processed\\" + self.arquivo_dados, 
                                  index_col='Data').rename(columns={'IBOV': 'Adj Close'})

        self.data.drop('Unnamed: 0', 
                       axis=1, 
                       inplace=True)
        self.data.drop('CDI mes', axis=1, inplace=True)
        
        self.X = self.data.drop(['Recessão'], 
                                axis=1)
        self.y = self.data["Recessão"]
        
        self.X_train, self.y_train =  (self.X.loc["2000-01-01":"2014-08-01"], 
                                       self.y.loc["2000-01-01":"2014-08-01"])
        self.X_test, self.y_test =  (self.X.loc["2014-08-01":], 
                                     self.y.loc["2014-08-01":])
        
        return self.data, self.X, self.y, self.X_train, self.y_train, self.X_test, self.y_test
    
    def _base_ml_concat(self):
        """Carregamento dos dados anteriores com a atualização do mês seguinte para a utilização do modelo de machine learning.

        Returns
            dataframe : dataframes com os dados carregados
        """
        dados_antigos = pd.read_excel(self.caminho_driveF_data + "\\processed\\" + self.base_antiga + '.xlsx').rename(columns={'IBOV': 'Adj Close'})
        dado_novo = pd.read_excel(self.caminho_driveF_data + "\\processed\\" + self.arquivo_dados).rename(columns={'IBOV': 'Adj Close'})
        self.data = pd.concat([dados_antigos, dado_novo.iloc[-1:, :]], 
                              ignore_index=True)
        self.data.drop('Unnamed: 0', 
                       axis=1, 
                       inplace=True)
        self.data.drop('CDI mes', axis=1, inplace=True)
        self.data.set_index('Data', 
                            inplace=True)
        
        self.data.to_excel('../data/processed/base_ml_concat-{data_hoje}.xlsx'.format(data_hoje = datetime.now().strftime("%Y-%m-%d")))

        # Exportando também para o Drive F
        self.data.to_excel(self.caminho_driveF_data + '\\processed\\base_ml_concat-{data_hoje}.xlsx'.format(data_hoje=datetime.now().strftime("%Y-%m-%d")))

        self.X = self.data.drop(['Recessão'], 
                                axis=1)
        self.y = self.data["Recessão"]
        
        self.X_train, self.y_train =  (self.X.loc["2000-01-01":"2014-08-01"], 
                                       self.y.loc["2000-01-01":"2014-08-01"])
        self.X_test, self.y_test =  (self.X.loc["2014-08-01":], 
                                     self.y.loc["2014-08-01":])
        
        return self.data, self.X, self.y, self.X_train, self.y_train, self.X_test, self.y_test
            
    def _ml_predicao(self):
        """Predição do modelo de machine learning.

        Returns:
            dataframe : dataframe com os dados preditos pelo modelo
        """
        with open('../pickle/rf_retreino_dez24.pkl', 
                  'rb') as f:
            self.modelo_rf = pickle.load(f)
            
        self.df_plot = self.data.copy()
        self.df_plot['recessão_prob'] = self.modelo_rf.predict_proba(self.X)[:,1]
        fpr, tpr, _ = roc_curve(self.y_test, self.modelo_rf.predict_proba(self.X_test)[:, 1])
        return self.modelo_rf, self.df_plot
    
    def _base_acessorio_temp(self): 

        """Função temporária para ler a base de indices do YF enquanto a API está com limite de Requests.
            A função lê a base indices_mensal_close.xlsx que deve ser atualizada na pasta data/raw

        Returns:
            dataframe : dataframe final com os dados carregados
        """
        # Carregando dados do Excel
        caminho_arquivo = self.caminho_driveF_data + "\\raw\\" + "indices_mensal_close.xlsx"
        indices_mensal_close = pd.read_excel(caminho_arquivo, index_col='Date')

        # Filtrando para considerar apenas índices a partir de 2002-05-01, primeira data em que há dados históricos para todos os index
        indices_mensal_close = indices_mensal_close[indices_mensal_close.index >= '2002-05-01']

        # Verificando dados vazios
        if indices_mensal_close.isnull().values.any():
            print("Atenção! O arquivo Excel contém valores vazios.\n" \
                "Valores vazios impactarão no cálculo de índice de turbulência e taxa de absorção. Verifique no arquivo exportado em data/processed.")

            indices_mensal_close.to_excel(self.caminho_driveF_data + "\\processed\\" + "indices_mensal_close.xlsx")
            
        while self.dados is None:
            try:
                self.dados = sgs.get({'SELIC': 4390,
                                    'Commodities': 27574})
                self.real_state = sgs.get({'Imovel': 28443})
            except:
                pass

        # Realizando merges
        merge_bcb = pd.merge(self.dados, 
                            self.real_state, 
                            how='outer', 
                            right_index=True, 
                            left_index=True)
        merge_bcb_ffill = merge_bcb.fillna(merge_bcb.rolling(10, min_periods=1).mean())
        
        display(merge_bcb_ffill)
        
        self.merge_final = pd.merge(merge_bcb_ffill, 
                                    indices_mensal_close, 
                                    how='outer', 
                                    right_index=True, 
                                    left_index=True)
        self.merge_final.dropna(inplace=True)

        display(self.merge_final)

        return self.df, self.merge_final, self.df_teste
    
    def _base_acessorio(self):
        """Carregamento dos dados necessários para o cálculo dos índices de turbulência e absorção.

        Returns:
            dataframe : dataframe final com os dados carregados
        """
        # Carregando dados
        indices_mensal = yf.download(tickers=["^BVSP", "^GSPC", "^IRX"], 
                            start="1967-06-30", 
                            end=self.data_corte,
                            interval="1mo")

        # Tratando
        indices_mensal_close = indices_mensal[['Close']]['Close']
        indices_mensal_close = indices_mensal_close.tz_localize(None)

        
        #Filtrando para considerar apenas índices a partir de 2002-05-01, primeira data em que há dados históricos para todos os index
        indices_mensal_close = indices_mensal_close[indices_mensal_close.index >= '2002-05-01']

        # Verificando dados vazios
        if indices_mensal_close.isnull().values.any():
                print("Atenção! A busca por índices em intervalo mensal via YF retornou valores vazios.\n" \
                "Os valores serão preenchidos pela série diária, utilizando o valor de fechamento do último dia do mês.")
                
                indicies_diarios = yf.download(tickers=["^BVSP", "^GSPC", "^IRX"], 
                                    start="1967-06-30", 
                                    end=self.data_corte,
                                    interval="1d")

                # retorna um dataframe com o fechamento do último dia do mês
                indices_ultimo_dia = indicies_diarios.resample('ME').last()
                indices_ultimo_dia_close = indices_ultimo_dia[['Close']]['Close']

                # Cria um índice auxiliar com (ano, mês) para ambos os DataFrames
                chave_df1 = pd.Series(indices_mensal_close.index.to_period('M'), index=indices_mensal_close.index)
                chave_df2 = pd.Series(indices_ultimo_dia_close.index.to_period('M'), index=indices_ultimo_dia_close.index)

                # para cada coluna da tabela mensal, cria um dicionário de valores da tabela com o último dia de cada mês
                for col in indices_mensal_close.columns:
                # Mapeia: chave (ano, mês) -> valor do último dia de fechamento 
                        mapa = dict(zip(chave_df2, indices_ultimo_dia_close[col]))

                # Preenche apenas onde for NaN, baseado no mês e ano
                indices_mensal_close[col] = indices_mensal_close[col].fillna(chave_df1.map(mapa))

                if indices_mensal_close.isnull().values.any():
                    print("Atenção! A busca por índices em intervalo diário via YF retornou valores vazios.\n" \
                "Valores vazios impactarão no cálculo de índice de turbulência e taxa de absorção. Verifique no arquivo exportado.")

                #indices_mensal_close.to_excel('indices_mensal_close.xlsx')
        
        while self.dados is None:
            try:
                self.dados = sgs.get({'SELIC': 4390,
                                      'Commodities': 27574})
                self.real_state = sgs.get({'Imovel': 28443})
            except:
                pass

        # Realizando merges
        merge_bcb = pd.merge(self.dados, 
                             self.real_state, 
                             how='outer', 
                             right_index=True, 
                             left_index=True)
        merge_bcb_ffill = merge_bcb.fillna(merge_bcb.rolling(10,min_periods=1).mean())
        
        display(merge_bcb_ffill)
        
        self.merge_final = pd.merge(merge_bcb_ffill, 
                                    indices_mensal_close, 
                                    how='outer', 
                                    right_index=True, 
                                    left_index=True)
        self.merge_final.dropna(inplace=True)

        display(self.merge_final)

        return self.df, self.merge_final, self.df_teste
    
    def _calc_turb(self):
        """Cálculo do índice de turbulência.

        Returns:
            dataframe : dataframe final com os valores do índice calculado
        """

        def calcula_ret(x):
            return np.log(x / x.shift(1))

        #self.merge_final.to_excel('merge_final.xlsx')
        self.df_merged_resampled_ret = self.merge_final.apply(calcula_ret)
        #self.df_merged_resampled_ret.to_excel('merge_resampled_ret.xlsx')
        display(self.df_merged_resampled_ret)

        # Calculando índice de turbulência
        view = self.df_merged_resampled_ret.copy()
        mu = view.mean(axis=0)
        sigma_inv = la.inv(view.cov())
        turbulence = self.df_merged_resampled_ret.apply(lambda x: np.sqrt((x-mu).dot(sigma_inv).dot((x-mu).transpose())), 
                                                        axis=1)

        df_rec = pd.read_excel(self.caminho_driveF_data + "\\raw\\" + "recessao_br.xlsx", index_col='Data')
        self.df_turb = pd.merge(pd.DataFrame(turbulence), df_rec, how='outer', left_index=True, right_index=True)#["2002-05-01":]
        self.df_turb.columns = ['Turbulência', 'Recessão']
        self.df_turb.dropna(inplace=True)

        threshold = np.quantile(turbulence.dropna(), 
                                0.75)

        aviso = []
        for idx, _ in self.df_turb.iterrows():
            if self.df_turb.loc[idx, 'Turbulência'] > threshold:
                aviso.append(1)
            else:
                aviso.append(0)

        self.df_turb['aviso_turb'] = aviso

        # Criando gráfico
        fig, ax = plt.subplots(figsize=(12,6))
        trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        threshold = np.quantile(turbulence.dropna(), 0.75)
        plt.title(f"Índice de Turbulência, Valor Crítico = {threshold}", fontsize=14)
        ax.plot(self.df_turb.index, self.df_turb['Turbulência'], c='black', label='Índice de Turbulência')
        plt.xlabel('Data')
        plt.ylabel('u.a.')
        plt.grid(which='both')

        # Forçando a escala do eixo y para automático
        ax.set_ylim(ax.get_ylim())

        # Removendo grids
        ax.grid(False)

        ax.fill_between(self.df_turb.index, 0, 8, color='r', where=self.df_turb['Turbulência'] > threshold, alpha=0.25, transform=trans, label='Valor Crítico para Índice de Turbulência')
        plt.legend(loc=2)
        plt.savefig(f'../reports/modelo_final/indice_turbulencia-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.png')

        # Salvando no drive F
        plt.savefig(f'{self.caminho_driveF_reports}\\indice_turbulencia-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.png')

        return self.df_merged_resampled_ret, self.df_turb
    
    def _calc_ar(self):
        """Cálculo do índice de absorção.

        Returns:
            dataframe : dataframe final com os valores do índice calculado
        """
        # Criando dataframe
        retornos = self.df_merged_resampled_ret.copy()
        retornos.dropna(inplace=True)
        retornos.reset_index(inplace=True)
        Ret = retornos.iloc[:, 1:]

        # Setando variáveis
        lb_period = 15
        nRow, nCol = Ret.shape
        n = nRow - lb_period
        ar = np.zeros(n)

        # Cálculando índice de absorção
        for i in range(n):
            start = i
            end = i + lb_period - 1
            ret = Ret.iloc[start:end, :]
            cov = np.cov(ret, 
                         rowvar=False)
            eigenval = np.linalg.eigvals(cov)
            sumeigenval = np.sum(eigenval)
            abs = np.divide(eigenval[1], 
                            sumeigenval)
            ar[i] = abs
        
        # Criando dataframe para gráfico
        self.plot_ar = pd.DataFrame(index=pd.date_range(end = self.df_merged_resampled_ret.index[-1] + relativedelta.relativedelta(months=1), periods = len(ar), freq='ME').to_pydatetime().tolist(), data=ar, columns=['AR'])
        #self.plot_ar.to_excel('plot_ar.xlsx')

        # Criando df
        self.plot_ar['Data2'] = self.plot_ar.index - pd.offsets.MonthEnd(0) - pd.offsets.MonthBegin(1)
        self.plot_ar.reset_index(inplace=True, drop=True)
        self.plot_ar.rename(columns={'Data2': 'Data'}, inplace=True)
        self.plot_ar.set_index('Data', drop=True, inplace=True)
        self.plot_ar.index = pd.to_datetime(self.plot_ar.index)

        threshold = np.quantile(self.plot_ar['AR'], 
                                0.75)

        aviso = []
        for idx, _ in self.plot_ar.iterrows():
            if self.plot_ar.loc[idx, 'AR'] > threshold:
                aviso.append(1)
            else:
                aviso.append(0)

        self.plot_ar['aviso_ar'] = aviso

        # Plotando
        fig, ax = plt.subplots(figsize=(12,6))
        threshold = np.quantile(self.plot_ar['AR'], 0.75)

        trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
        ax.plot(self.plot_ar.index, self.plot_ar['AR'], c='black', label='Taxa de Absorção')
        ax.fill_between(self.plot_ar.index, 0, 1, color='r', where=self.plot_ar['AR'] > threshold, alpha=0.25, transform=trans, label='Valor Crítico para Taxa de Absorção')
        plt.ylim(0, 0.5)
        plt.title(f'Taxa de Absorção, Valor Crítico = {threshold}')
        plt.xlabel('Data')
        plt.ylabel('u.a.')
        plt.grid(which='both')
        plt.legend(loc=2)
        plt.savefig(f'../reports/modelo_final/taxa_absorcao-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.png')

        #Salvando no drive F
        plt.savefig(f'{self.caminho_driveF_reports}\\taxa_absorcao-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.png')


        return self.plot_ar
    
    def _scala_acessorio(self):
        """Realiza o scalonamento dos índices de turbulência e acessórios.

        Returns:
            dataframe : dataframe final com os índices scalonados
        """
        with open('../pickle/scaler_turb_dez24.pkl', 
                  'rb') as f:
            scaler_turb = pickle.load(f)

        with open('../pickle/scaler_ar_dez24.pkl', 
                  'rb') as f:
            scaler_ar = pickle.load(f)
        
        turb_scalado_fut = scaler_turb.transform(self.df_turb[['Turbulência']])
        AR_scalado_fut = scaler_ar.transform(self.plot_ar[['AR']])
        self.df_turb['turb_scalado'] = turb_scalado_fut
        self.plot_ar['AR_scalado'] = AR_scalado_fut
        return self.df_turb, self.plot_ar
    
    def _modelo_final(self):
        """Realiza a ponderação entre os três modelos, gerando o modelo de risco sistêmico final.

        Returns:
            dataframe : dataframe com os dados finais do modelo de risco sistêmico
        """
        A = np.array([
                    [0.031610, 0.398111, 0.053686], # 2013-10-01
                    [0.016751, 0.085835, 0.534042], # 2008-05-01
                    [0.105641, 0.301298, 0.187660], # 2014-02-01
                    ])
        B = np.array([0.55, 0.55, 0.55])
        X2 = np.linalg.solve(A, 
                             B)
        #self.df_plot.to_excel("df_plot_1.xlsx")
        self.df_plot = self.df_plot.loc[~self.df_plot.index.duplicated(keep='first')]
        #self.df_plot.to_excel("df_plot_2.xlsx")
        #self.df_turb.to_excel("df_turb_1.xlsx")
        self.df_turb = self.df_turb.loc[~self.df_turb.index.duplicated(keep='first')]
        #self.df_turb.to_excel("df_turb_2.xlsx")
        #self.plot_ar.to_excel('plot_ar_1.xlsx')
        self.plot_ar = self.plot_ar.loc[~self.plot_ar.index.duplicated(keep='first')]
        #self.plot_ar.to_excel('plot_ar_2.xlsx')
        dfs4 = [self.df_plot[["recessão_prob"]], self.df_turb, self.plot_ar]

        self.teste_merge4 = pd.concat(dfs4, 
                                      join='outer', 
                                      axis=1)
        self.teste_merge4.fillna(0, 
                                 inplace=True)

        self.teste_merge4['x_recessão_prob'] = X2[0]
        self.teste_merge4['y_turb_scalado'] = X2[1]
        self.teste_merge4['z_AR_scalado'] = X2[2]
        self.teste_merge4['mod_final'] = (self.teste_merge4['x_recessão_prob'] * self.teste_merge4['recessão_prob']) + (self.teste_merge4['y_turb_scalado'] * self.teste_merge4['turb_scalado']) + (self.teste_merge4['z_AR_scalado'] * self.teste_merge4['AR_scalado'])
        
        # Tratamento de outlier
        val = []
        for i in self.teste_merge4.index:
            if self.teste_merge4.loc[i, 'recessão_prob'] > 0.45:
                val.append(self.teste_merge4.loc[i, 'recessão_prob'])
            else:
                val.append(self.teste_merge4.loc[i, 'mod_final'])

        self.teste_merge4['add'] = val

        val2 = []
        for i in self.teste_merge4.index:
            if self.teste_merge4.loc[i, 'add'] >= 1:
                val2.append(1)
            else:
                val2.append(self.teste_merge4.loc[i, 'add'])

        self.teste_merge4['add2'] = val2

        #self.teste_merge4.to_excel('teste_merge4.xlsx')

        return self.teste_merge4
    
    def _plot_rs(self):
        """Realiza a criação do gráfico do risco sistêmico.
        """
        prev_antes = pd.read_excel(self.caminho_driveF_data + "\\final\\" + self.prev_anterior+'.xlsx', index_col=0) # Setando o index da coluna
        prev_antes['Probabilidade'] = prev_antes['Probabilidade']/100
        prev_agr = self.teste_merge4[['add2']].reset_index()
        prev_agr.columns = ['Data', 'Probabilidade']
        plot_f = pd.concat([prev_antes, prev_agr.iloc[-1:, :]])
        plot_f.set_index('Data', inplace=True, drop=True)        
        fig = px.line(plot_f.reset_index(), x='Data', y='Probabilidade',
                        title="Modelo Final (Ponderação de Indicadores)")

        fig.add_hrect(y0=0,
                      y1=0.65,
                      line_width=0,
                      fillcolor="green",
                      opacity=0.3,
                      annotation_text="Baixa Probabilidade",
                      annotation_position="bottom right",
                      annotation_font_size=14,
                      annotation_font_color="black")
        fig.add_hrect(y0=0.65,
                      y1=0.80,
                      line_width=0,
                      fillcolor="yellow",
                      opacity=0.6,
                      annotation_text="Média Probabilidade",
                      annotation_position="bottom right",
                      annotation_font_size=14,
                      annotation_font_color="black")
        fig.add_hrect(y0=0.80,
                      y1=1,
                      line_width=0,
                      fillcolor="red",
                      opacity=0.8,
                      annotation_text="Alta Probabilidade",
                      annotation_position="bottom right",
                      annotation_font_size=14,
                      annotation_font_color="black")
        fig.update_layout(showlegend=False, 
                          width=1200, 
                          height=600, 
                          yaxis=dict(tickformat=".1%"))
        fig.update_xaxes(title_font_family="Arial")

        plotly.offline.plot(fig, 
                            filename=f'../reports/modelo_final/risco_sistemico-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.html', 
                            auto_open=False)
        
        # Salvando no drive F
        plotly.offline.plot(fig, 
                            filename=f'{self.caminho_driveF_reports}\\risco_sistemico-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.html', 
                            auto_open=False)
        
    def _salva_excel(self):
        prev_antes = pd.read_excel(self.caminho_driveF_data + "\\final\\" +self.prev_anterior+'.xlsx')
        prev_antes['Probabilidade'] = prev_antes['Probabilidade']/100
        prev_agr = self.teste_merge4[['add2']].reset_index()
        prev_agr.columns = ['Data', 'Probabilidade']
        plot_f = pd.concat([prev_antes, prev_agr.iloc[-1:, :]])

        self.df_excel = plot_f.copy()
        self.df_excel['Probabilidade'] = self.df_excel['Probabilidade']*100
        
        self.df_excel = self.df_excel[['Data','Probabilidade']]
        self.df_excel.to_excel(f'../data/final/risco_sistemico_excel-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')
        self.teste_merge4.to_excel(f'../data/final/risco_sistemico_todos_indicadores-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')
        
        ranking_var = np.abs(self.data.iloc[-2:, :].pct_change().T).sort_values(by=self.data_modelo, ascending=False).iloc[:, 1:]
        var_ult_mes = self.data[ranking_var.index[:10]].iloc[-2:, :]
        ranking_var.to_excel(f'../data/final/rank_variacao_variaveis-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')
        var_ult_mes.to_excel(f'../data/final/variacao_variavel_ult_mes-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')

        self.plot_ar.to_excel(f'../data/final/taxa_absorcao-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')
        self.df_turb.to_excel(f'../data/final/indice_turbulencia-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')

         # Salvando no Drive F

        self.df_excel.to_excel(f'{self.caminho_driveF_data}\\final\\risco_sistemico_excel-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')
        self.teste_merge4.to_excel(f'{self.caminho_driveF_data}\\final\\risco_sistemico_todos_indicadores-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')
        ranking_var.to_excel(f'{self.caminho_driveF_data}\\final\\rank_variacao_variaveis-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')
        var_ult_mes.to_excel(f'{self.caminho_driveF_data}\\final\\variacao_variavel_ult_mes-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')
        self.plot_ar.to_excel(f'{self.caminho_driveF_data}\\final\\taxa_absorcao-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')
        self.df_turb.to_excel(f'{self.caminho_driveF_data}\\final\\indice_turbulencia-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')


        return print(self.df_excel)
        
    def _pega_variaveis_tudo(self):
        """Realiza a mensuração das variáveis mais importantes para o modelo usando a permutação
        """
        data_va = pd.read_excel(self.caminho_driveF_data + "\\processed\\" + self.arquivo_dados, 
                                  index_col='Data').rename(columns={'IBOV': 'Adj Close'})
        data_va.drop('CDI mes', axis=1, inplace=True)
        X = data_va.drop(['Recessão'], 
                         axis=1)
        y = data_va["Recessão"]

        X_train, y_train =  (X.loc["2000-01-01":"2014-08-01"], 
                             y.loc["2000-01-01":"2014-08-01"])
        X_test, y_test =  (X.loc["2014-08-01":], 
                           y.loc["2014-08-01":])

        sm = SMOTE(random_state=42)
        X_train_smote, y_train_smote = sm.fit_resample(X_train, 
                                                       y_train)
        
        rf = RandomForestClassifier(random_state=42, 
                                    n_estimators=300, 
                                    min_samples_leaf=2, 
                                    max_depth=5)
        rf.fit(X_train_smote, 
               y_train_smote)
        
        result = permutation_importance(rf, 
                                        X_test, 
                                        y_test, 
                                        n_repeats=10, 
                                        random_state=42, 
                                        n_jobs=2)

        sorted_importances_idx = result.importances_mean.argsort()
        importances = pd.DataFrame(result.importances[sorted_importances_idx].T,
                                   columns=X.columns[sorted_importances_idx])

        a = importances[importances.columns[importances.mean(axis=0) > 0 ]].columns
        df = pd.DataFrame(data={'Variáveis': a}).sort_index(ascending=False).reset_index(drop=True)
        df.index = df.index +1
        important = np.abs(importances[a]).median().sort_values(ascending=False)      
        important = important.rename(index={'Adj Close': 'Ibovespa'})
        df_important = pd.DataFrame(data={'Variaveis': important.index,
                                          'Erro': important.values})
        df_important['Data'] = self.data_modelo
        df_important.set_index('Data', inplace=True)
        
        df_important.loc[df_important['Variaveis'] == 'CDI mes', 'Erro'] = df_important.loc[df_important['Variaveis'] == 'SELIC mes', 'Erro']
        
        colors = sns.color_palette("coolwarm", len(df_important))
        plt.figure(figsize=(12,6))
        plt.title('Análise de variáveis para o modelo de Random Forest utilizando Permutação de importância')
        ax = sns.barplot(x=df_important[df_important['Erro'] > 0]['Erro'], 
                         y=df_important[df_important['Erro'] > 0]['Variaveis'], 
                         orient='h')#, palette=colors)
        ax.bar_label(ax.containers[0], 
                     fmt='%.3f')
        plt.xlabel('Diferença do erro do modelo original')
        plt.ylabel('Variáveis')
        plt.savefig(f'../reports/modelo_final/risco_sistemico_variaveis-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.png', bbox_inches='tight')
        
        # Salvando no drive F
        plt.savefig(f'{self.caminho_driveF_reports}\\risco_sistemico_variaveis-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.png', bbox_inches='tight')
        
        df_important[df_important['Erro'] > 0].to_excel(f'../reports/modelo_final/risco_sistemico_variaveis-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')
        
        # Exportar também para o drive F
        df_important[df_important['Erro'] > 0].to_excel(f'{self.caminho_driveF_reports}\\risco_sistemico_variaveis-{date.today().year}.{str(date.today().month).zfill(2)}.{str(date.today().day).zfill(2)}.xlsx')


    def _pega_variaveis_futuro(self):
        """Realiza a mensuração das variáveis mais importantes para o modelo usando a permutação
        """
        data_va = pd.read_excel(self.caminho_driveF_data + "\\processed\\" + 'base_ml_concat-{data_hoje}.xlsx'.format(data_hoje=datetime.now().strftime("%Y-%m-%d")), 
                                  index_col='Data').rename(columns={'IBOV': 'Adj Close'})
        X = data_va.drop(['Recessão'], 
                         axis=1)
        y = data_va["Recessão"]

        X_train, y_train =  (X.loc["2000-01-01":"2014-08-01"], 
                             y.loc["2000-01-01":"2014-08-01"])
        X_test, y_test =  (X.loc["2014-08-01":], 
                           y.loc["2014-08-01":])

        sm = SMOTE(random_state=42)
        X_train_smote, y_train_smote = sm.fit_resample(X_train, 
                                                       y_train)
        
        rf = RandomForestClassifier(random_state=42, 
                                    n_estimators=300, 
                                    min_samples_leaf=2, 
                                    max_depth=5)
        rf.fit(X_train_smote, 
               y_train_smote)
        
        result = permutation_importance(rf, 
                                        X_test, 
                                        y_test, 
                                        n_repeats=10, 
                                        random_state=42, 
                                        n_jobs=2)

        sorted_importances_idx = result.importances_mean.argsort()
        importances = pd.DataFrame(result.importances[sorted_importances_idx].T,
                                   columns=X.columns[sorted_importances_idx])

        a = importances[importances.columns[importances.mean(axis=0) > 0 ]].columns
        df = pd.DataFrame(data={'Variáveis': a}).sort_index(ascending=False).reset_index(drop=True)
        df.index = df.index +1
        important = np.abs(importances[a]).median().sort_values(ascending=False)      
        
        colors = sns.color_palette("coolwarm", len(important))
        plt.figure(figsize=(12,6))
        plt.title('Análise de variáveis para o modelo de Random Forest utilizando Permutação de importância')
        ax = sns.barplot(x=important[important > 0].values, 
                         y=important[important > 0].index, 
                         orient='h')
        ax.bar_label(ax.containers[0], 
                     fmt='%.3f')
        plt.xlabel('Diferençado do erro do modelo original')
        plt.show()
        
    def roda_modelo(self, att='tudo', base_antiga=None, prev_anterior=None):
        self.base_antiga = base_antiga
        self.prev_anterior = prev_anterior
        if att == 'tudo':
            self.data, self.X, self.y, self.X_train, self.y_train, self.X_test, self.y_test = self._base_ml()
        elif att == 'futuro':
            self.data, self.X, self.y, self.X_train, self.y_train, self.X_test, self.y_test = self._base_ml_concat()
        self.modelo_rf, self.df_plot = self._ml_predicao()
        self.df, self.merge_final, self.df_teste = self._base_acessorio_temp()
        self.df_merged_resampled_ret, self.df_turb = self._calc_turb()
        self.plot_ar = self._calc_ar()
        self.df_turb, self.plot_ar = self._scala_acessorio()
        self.teste_merge4 = self._modelo_final()
        self._plot_rs()
        self._salva_excel()
        if att == 'tudo':
            self._pega_variaveis_tudo()
        elif att == 'futuro':
            self._pega_variaveis_tudo()