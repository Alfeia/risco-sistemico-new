"""Executa o procedimento do Risco Sistêmico
Gabriel Pires GRC/GR - 01/12/2023

Esse script tem como função rodar todos os módulos necessários para realizar
a atualização do risco sistêmico, gerar suas variáveis e inserir os dados no SQL Server.

Utilização do script:
    python att_risco_sistemico.py data_inicio, data_fim, att_s, base, salva:
        atualizando todos os dados:
            python att_risco_sistemico.py 2023-11-01 2023-11-30 tudo sem sim
        usando os dados anteriores e atualizando só o mes futuro:
            python att_risco_sistemico.py 2023-11-01 2023-11-30 futuro teste_outubro sim
"""

import sys
sys.path.insert(0, './models/')
from extrai_dados import BancoDados
from risco_sistemico import RiscoSistemico
from insert_sql import InsereSQL
import warnings
warnings.filterwarnings("ignore", message=".*The 'nopython' keyword.*")

def main(data_inicio, data_fim, att_s, base, salva):
    print('####################################')
    print('Iniciando script...')
    print('Modelo de Risco Sistêmico - GRC/GR')
    print('####################################')
    banco_dados = BancoDados(data_inicio).cria_base()
    print('####################################')
    if base == 'sem':
        risc_sistemico = RiscoSistemico(data_inicio, data_fim).roda_modelo(att=att_s)
    else:
        risc_sistemico = RiscoSistemico(data_inicio, data_fim).roda_modelo(att=att_s, base_antiga=base)
    
    if salva == 'sim':
        InsereSQL().dados_sistemico()
    else:
        pass
    
if __name__ == '__main__':
    main(str(sys.argv[1]), str(sys.argv[2]), str(sys.argv[3]), str(sys.argv[4]), str(sys.argv[5]))