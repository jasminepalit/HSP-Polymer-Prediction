import Prediction_Scripts.predict_hsp as hsp
# smiles = ["CCO", "CCN", "HCl"]
# smiles = [
# 'FC(F)(C(F)(F)C(=O)O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F',

# 'FC(F)(C(F)(F)S(=O)(=O)O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F',

# 'OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F',

# 'C(C(C(C(F)(F)S(=O)(=O)O)(F)F)(F)F)(C(C(F)(F)F)(F)F)(F)F',

# 'OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F',

# 'C(=O)(C(C(F)(F)F)(OC(C(C(F)(F)F)(F)F)(F)F)F)O',

# 'FC(C(=O)O)=C',

# 'OCC(F)(F)F',

# 'OC(C(F)(F)F)C(F)(F)F',

# 'FC(F)(F)CCC(O)CC(F)(F)F',

# 'OC(=O)C(F)(F)F',

# 'CCCC(=O)C1=CC=C(C=C1)F',

# 'COC1=CC=C(C=C1)F',

# 'C=COC(=O)C(F)(F)F'

# ]
smiles = [
   'CC1=CC[C@@H](CC1)C(=C)C'
]
vals = hsp.predict_smiles(smiles)
print(vals)
print(vals.columns)

final_df = vals[['SMILES', 'Predicted_dD', 'Predicted_DP', 'Predicted_dH']]
print(final_df)

final_df.to_csv('PFASValues_All.csv', index=False)
