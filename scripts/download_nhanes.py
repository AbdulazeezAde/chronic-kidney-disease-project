import sys
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.feature_engineering import ckd_epi_2021

BASE_URL = "https://wwwn.cdc.gov/nchs/data/nhanes/public/2017/datafiles/"

FILES = {
    "DEMO": "DEMO_J.XPT",
    "DIQ": "DIQ_J.XPT",
    "BPQ": "BPQ_J.XPT",
    "BIOPRO": "BIOPRO_J.XPT",
    "CBC": "CBC_J.XPT",
    "ALB_CR": "ALB_CR_J.XPT",
    "BPX": "BPX_J.XPT",
}

def download_xpt(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size < 1024 * 10:
        dest.unlink()
    if dest.exists():
        return True
    print(f"Downloading {dest.name}...")
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response, open(dest, 'wb') as out_file:
            out_file.write(response.read())
        return True
    except Exception as e:
        print(f"Failed to download {dest.name}: {e}")
        if dest.exists(): dest.unlink()
        return False

def main():
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    dfs = {}
    for key, filename in FILES.items():
        url = BASE_URL + filename
        dest = raw_dir / filename
        if not download_xpt(url, dest): continue
            
        try:
            with open(dest, 'rb') as f:
                if b'HEADER RECORD' not in f.read(20): continue
            dfs[key] = pd.read_sas(dest, encoding='utf-8')
            print(f"Loaded {filename}: {dfs[key].shape}")
        except Exception as e:
            print(f"Failed to load {filename}: {e}")

    if not dfs:
        print("No datasets were downloaded successfully.")
        return

    print("\nMerging datasets on SEQN...")
    df = dfs["DEMO"]
    for key in ["DIQ", "BPQ", "BIOPRO", "CBC", "ALB_CR", "BPX"]:
        if key in dfs:
            df = df.merge(dfs[key], on="SEQN", how="left")
            
    print(f"Merged shape: {df.shape}")
    
    # Safe column extraction
    def get_col(c):
        return df.get(c, pd.Series(np.nan, index=df.index))

    # 1. Demographics
    df['age'] = get_col('RIDAGEYR')
    df['sex'] = get_col('RIAGENDR').map({1: 1, 2: 0}) 
    
    # 2. Labs (Correct 2017-2018 variable names)
    df['sc'] = get_col('LBXSCR')   # Serum Creatinine
    df['bu'] = get_col('LBXSBU')   # Blood Urea Nitrogen
    df['hemo'] = get_col('LBXHGB') # Hemoglobin
    df['pcv'] = get_col('LBXHCT')  # Hematocrit
    df['wbcc'] = get_col('LBXWBCSI') # White Blood Cell Count
    df['rbcc'] = get_col('LBXRBCSI') # Red Blood Cell Count
    df['bgr'] = get_col('LBXSGL')  # Glucose
    df['sod'] = get_col('LBXSNASI')# Sodium
    df['pot'] = get_col('LBXSKSI') # Potassium
    
    # 3. Blood Pressure 
    bp_cols = [c for c in df.columns if c.startswith('BPXDI')]
    df['bp'] = df[bp_cols].mean(axis=1) if bp_cols else np.nan
        
    # 4. Questionnaires
    df['dm'] = get_col('DIQ010').map({1: 1, 2: 0, 3: np.nan}) 
    df['htn'] = get_col('BPQ020').map({1: 1, 2: 0}) 
    
    # 5. UACR (Already calculated by CDC in mg/g)
    df['uacr'] = get_col('URDACT')
    
    # 6. Calculate eGFR using our 2021 CKD-EPI formula
    df['egfr'] = ckd_epi_2021(df['sc'], df['age'], df['sex'])
    
    # 7. Define Target (KDIGO Guidelines)
    has_egfr = df['egfr'].notna()
    has_uacr = df['uacr'].notna()
    df = df[has_egfr | has_uacr].copy()
    
    df['target'] = 0
    df.loc[df['egfr'] < 60, 'target'] = 1
    df.loc[df['uacr'] >= 30, 'target'] = 1
    
    # 8. Select final columns
    keep_cols = ['age', 'sex', 'sc', 'bu', 'hemo', 'pcv', 'wbcc', 'rbcc', 
                 'bgr', 'sod', 'pot', 'bp', 'dm', 'htn', 'target']
    keep_cols = [c for c in keep_cols if c in df.columns]
    
    df_final = df[keep_cols].dropna(subset=['target'])
    
    out_path = Path("data/raw/nhanes_ckd.csv")
    df_final.to_csv(out_path, index=False)
    
    print(f"\nSuccessfully saved NHANES dataset to {out_path}")
    print(f"Final Shape: {df_final.shape}")
    print("Target distribution:")
    print(df_final['target'].value_counts())

if __name__ == "__main__":
    main()