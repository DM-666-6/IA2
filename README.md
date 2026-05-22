# IA2


dica : usar K-Means++ para problemas de inicialização

1 - escolher k observações como centróides 

2 - para cada ponto calcular a distância aos k centróides 

3 - para cada ponto atribuir a um dos k grupos (ao grupo do centróide mais próximo)

        Yi = min(Xi - cl)²   ; l = 1...k
        cl --> coordenada do l-centróide 

4 - recalcular a localização dos k centróides 
         
        cl = (1/|Y|) x  Σ Xi

    -- critério de paragem: 

         Σ j (cj(i+1) - cj(i)) <  e
         e =~ 0.001




- load the data 
- select meaningfull columns 
- process null-values
- scaling data( min - max )
- compute cluster


elbow method - select the best k


# IDEIAS PARA O PROJETO:

- categorizar clientes por níveis de satisfação
- categorizar clientes por comportamento/atividades
- prever tendências de mercado de acordo com as suas flutuações
- deteção de atividades suspeitas 
- categorizar tipo de ajuda necessária em customer service de acordo com as necessidades apresentadas 



correr app:

source .venv/bin/activate
streamlit run run_webapp.py
