import random
import Prediction_Scripts.make_dot_plot as dot

import Prediction_Scripts.predict_hsp as hsp
import pandas as pd
import Prediction_Scripts.plot_carbons as pl

# Groups sourced: https://www.masterorganicchemistry.com/2010/10/06/functional-groups-organic-chemistry/#six



lactic_acid = ['CC(O)C(=O)', 'OC(C)C(=O)', 'O']
glycolic_acid = ['OCC(=O)', 'OCC(=O)', 'O']

chain_length = 100

pla_fracs = [0.25, 0.5, 0.75]

shuffles = 100

monomers = [lactic_acid, glycolic_acid]

orders = []
for pla_frac in pla_fracs:
    orders.append([0] * int(chain_length * pla_frac) + [1] * int(chain_length * (1 - pla_frac)))


all_data = pd.DataFrame(columns=['Predicted_dD', 'Predicted_DP', 'Predicted_dH', 'SMILES', 'PLA Fraction', 'Order'])



def generate_smiles(order):
    global monomers
    smiles = ""
    for i in range(len(order)):
        if i == 0:
            smiles += monomers[order[i]][0]
        elif i == len(order) - 1:
            smiles += monomers[order[i]][2]
        else:
            smiles += monomers[order[i]][1]
    return smiles

iter = 0

for i, pla_frac in enumerate(pla_fracs):
    for j in range(shuffles):
        order = orders[i].copy()
        random.shuffle(order)

        smiles = generate_smiles(order)
        vals = hsp.predict_smiles([smiles])
        all_data.loc[iter] = [vals['Predicted_dD'].values[0], vals['Predicted_DP'].values[0], vals['Predicted_dH'].values[0], smiles, pla_frac, order]
        iter += 1
        print(f"Processed monomer count: {iter}/{shuffles * len(pla_fracs)} for PLA fraction: {pla_frac}")

print(all_data.head())
all_data.to_csv('Data/PLGA_Predictions_100_shuffles.csv', index=False)

for pla_frac in pla_fracs:
    subset = all_data[all_data['PLA Fraction'] == pla_frac]
    

    dot.plot_hsp_dot_plot(
    dD_df=subset['Predicted_dD'],
    dP_df=subset['Predicted_DP'],
    dH_df=subset['Predicted_dH'],
    type='copolymer',
    name=f'Plots/copolymer_plot_PLGA_{pla_frac}_100_shuffles.png')