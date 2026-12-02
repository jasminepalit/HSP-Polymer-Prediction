import Prediction_Scripts.predict_hsp as hsp
import pandas as pd
import Prediction_Scripts.plot_carbons as pl

# Groups sourced: https://www.masterorganicchemistry.com/2010/10/06/functional-groups-organic-chemistry/#six

ethylene = "C=C"
vinyl_chloride = "CC(Cl)"
styrene = "CC(c1ccccc1)"

ethylene_terepthalate = "C(=O)c1ccc(cc1)C(=O)OCCO"
# ether_ether_ketone = "O=C(C1=CC=C(F)C=C1)C2=CC=C(F)C=C2OC1=CC=C(O)C=C1"
# etherimide ="CC(C)(c1ccc(Oc2ccc3c(c2)C(=O)OC3=O)cc1)c1ccc(Oc2ccc3c(c2)C(=O)OC3=O)cc1.Nc1cccc(N)c1"
monomers = [ styrene, ethylene_terepthalate]


dD_values = pd.DataFrame(columns=monomers)
dP_values = pd.DataFrame(columns=monomers)
dH_values = pd.DataFrame(columns=monomers)


monomer_count = 100

for i in range(1, monomer_count + 1):
    smiles = [monomer * i for monomer in monomers]
    
    smiles[1] = "OCCO" + smiles[1]
    vals = hsp.predict_smiles(smiles)
    dD_values.loc[i] = vals['Predicted_dD'].values
    dP_values.loc[i] = vals['Predicted_DP'].values
    dH_values.loc[i] = vals['Predicted_dH'].values
    print(f"Processed monomer count: {i}/{monomer_count}")

print(dD_values.head(), "dP:",dP_values.head(), dH_values.head())
pl.plot_hsp_functional_groups(dD_values, dP_values, dH_values, 'monomer')