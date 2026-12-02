import pandas as pd
import Prediction_Scripts.make_dot_plot as dot

all_data = pd.read_csv('Data/PLGA_Predictions_100_shuffles.csv')

pla_fracs = [0.25, 0.5, 0.75]

for pla_frac in pla_fracs:
    subset = all_data[all_data['PLA Fraction'] == pla_frac]
    

    dot.plot_hsp_dot_plot(
    dD_df=subset['Predicted_dD'],
    dP_df=subset['Predicted_DP'],
    dH_df=subset['Predicted_dH'],
    type='copolymer',
    name=f'Plots/copolymer_plot_PLGA_{pla_frac}_100_shuffles.png',
    frac = pla_frac)

