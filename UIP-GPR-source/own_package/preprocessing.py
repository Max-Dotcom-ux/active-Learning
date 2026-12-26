import pandas as pd
import os


def preprocess_new_data(read_excel_file, write_dir):
    print(">>> preprocessing reading:", read_excel_file)

    df = pd.read_excel(read_excel_file, engine='openpyxl')
    print(">>> columns:", df.columns.tolist())

    feature_names = ['X1', 'X2', 'X3', 'X4', 'X5']
    label_names = ['VOC', 'JSC', 'FF']
    required_cols = feature_names + label_names

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Missing required columns: {missing}. \
Expected raw file columns after removing solvent X2 are: {required_cols}"
        )

    df = df[required_cols].copy()
    df[required_cols] = df[required_cols].apply(pd.to_numeric, errors='coerce')
    bad_rows = df[df[required_cols].isna().any(axis=1)]
    if len(bad_rows) > 0:
        print(">>> dropping invalid rows during preprocessing:")
        print(bad_rows)
    df = df.dropna(subset=required_cols).reset_index(drop=True)

    df_feat = df[feature_names].copy()
    df_lbl = df[label_names].copy()

    os.makedirs(write_dir, exist_ok=True)
    excel_name = os.path.join(write_dir, 'Data_loader_Processed.xlsx')

    with pd.ExcelWriter(excel_name, engine='openpyxl') as writer:
        df_feat.to_excel(writer, sheet_name='features', index=False)
        df_lbl.to_excel(writer, sheet_name='cutoff', index=False)

    print(f"Data processed and saved to {excel_name}")
