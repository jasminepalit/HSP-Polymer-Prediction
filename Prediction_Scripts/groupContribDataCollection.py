import pandas as pd
import Prediction_Scripts.groupContrib as gc

verbose = True
data = pd.read_csv("HSPFind/VaultedParametersDonAcc.csv", delimiter = "|")

if (verbose):
    print(data.head())
    
smiles = data['SMILES'].copy().to_list()
while '-' in smiles:
    smiles.remove('-')


if (verbose):
    print(smiles)
    
group_hsps = gc.predict_hsp_first_order(smiles)

if (verbose):
    print(group_hsps.head(), group_hsps.shape)
    
group_hsps.to_csv("groupContributionHSPValues_Vault.csv")