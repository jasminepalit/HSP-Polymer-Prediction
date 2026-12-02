import Prediction_Scripts.predict_hsp as hsp
import pandas as pd
import Prediction_Scripts.plot_carbons as pl

# Groups sourced: https://www.masterorganicchemistry.com/2010/10/06/functional-groups-organic-chemistry/#six

alkene = "=C"
alkyne = "#C"
alkane = "C"
alcohol = "O"
carboxylic_acid = "(=O)O"
# ether = "COC"
fluoride = "F"
chloride = "Cl"
thiol = "S"
alehyde = "=O"
acid_chloride = "(=O)Cl"
nirile = "#N"
nitro = "(=O)N"
azide = "N"

groups = [alcohol, carboxylic_acid, fluoride, chloride, thiol, alehyde, acid_chloride, nirile, nitro, azide]

dD_values = pd.DataFrame(columns=groups)
dP_values = pd.DataFrame(columns=groups)
dH_values = pd.DataFrame(columns=groups)

carbon_count = 100

for i in range(1, carbon_count + 1):
    smiles = [alkane * i + group for group in groups]
    vals = hsp.predict_smiles(smiles)      
    dD_values.loc[i] = vals['Predicted_dD'].values
    dP_values.loc[i] = vals['Predicted_DP'].values
    dH_values.loc[i] = vals['Predicted_dH'].values

print(dD_values.head(), "dP:",dP_values.head(), dH_values.head())
pl.plot_hsp_functional_groups(dD_values, dP_values, dH_values, 'carbon')