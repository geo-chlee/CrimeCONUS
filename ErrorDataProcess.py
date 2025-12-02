import pandas as pd
import os
import re
import sys
import numpy as np
import SEKNN

def get_f_list(f_name,data_dir)->list:
    result=[]
    for file_name in os.listdir(data_dir):
        if file_name.endswith('.csv') and f_name in file_name.lower():
            file_path = os.path.join(data_dir, file_name)
            result.append((file_path, file_name))
    return result

def filter_zero_yr(df_rape:pd.DataFrame,start_year=1985,end_year=2023)->pd.DataFrame:
    records = []
    for year in range(start_year, end_year + 1):
        # Identify year-month columns using regex
        year_cols = [col for col in df_rape.columns if re.match(rf'^y{year}_\d{{1,2}}$', col)]
        if not year_cols:
            continue

        # Filter rows where all selected year columns are zero
        mask = (df_rape[year_cols] == 0).all(axis=1)
        matching_oris = df_rape.loc[mask, "ori"]

        # Append found ori values with the year into records
        for ori_val in matching_oris:
            records.append({"ori": ori_val, "year": year})

    # Build and return a single dataframe of appended results
    return pd.DataFrame.from_records(records, columns=["ori", "year"])

def filter_neg_yr(df_rape:pd.DataFrame,start_year=1985,end_year=2023)->pd.DataFrame:
    records = []
    for year in range(start_year, end_year + 1):
        # Identify year-month columns using regex
        year_cols = [col for col in df_rape.columns if re.match(rf'^y{year}_\d{{1,2}}$', col)]
        if not year_cols:
            continue

        # Filter rows where all selected year columns are zero
        mask = (df_rape[year_cols] < 0).all(axis=1)
        matching_oris = df_rape.loc[mask, "ori"]

        # Append found ori values with the year into records
        for ori_val in matching_oris:
            records.append({"ori": ori_val, "year": year})

    # Build and return a single dataframe of appended results
    return pd.DataFrame.from_records(records, columns=["ori", "year"])

def filter_qt_yr(df_rape: pd.DataFrame, start_year=1985, end_year=2023) -> pd.DataFrame:
    records = []
    target_months = [3, 6, 9, 12]
    for year in range(start_year, end_year + 1):
        # Columns for target months
        target_cols = [f'y{year}_{m}' for m in target_months if f'y{year}_{m}' in df_rape.columns]
        # Columns for other months
        other_cols = [col for col in df_rape.columns if re.match(rf'^y{year}_\d{{1,2}}$', col) and col not in target_cols]
        if not target_cols or not other_cols:
            continue

        # Mask: target months < 0 and other months == 0
        mask = (df_rape[target_cols] > 0).all(axis=1) & (df_rape[other_cols] == 0).all(axis=1)
        matching_oris = df_rape.loc[mask, "ori"]

        for ori_val in matching_oris:
            records.append({"ori": ori_val, "year": year})

    return pd.DataFrame.from_records(records, columns=["ori", "year"])

def filter_bi_yr(df_rape: pd.DataFrame, start_year=1985, end_year=2023) -> pd.DataFrame:
    records = []
    target_months = [6, 12]
    for year in range(start_year, end_year + 1):
        # Columns for target months
        target_cols = [f'y{year}_{m}' for m in target_months if f'y{year}_{m}' in df_rape.columns]
        # Columns for other months
        other_cols = [col for col in df_rape.columns if re.match(rf'^y{year}_\d{{1,2}}$', col) and col not in target_cols]
        if not target_cols or not other_cols:
            continue

        # Mask: target months < 0 and other months == 0
        mask = (df_rape[target_cols] > 0).all(axis=1) & (df_rape[other_cols] == 0).all(axis=1)
        matching_oris = df_rape.loc[mask, "ori"]

        for ori_val in matching_oris:
            records.append({"ori": ori_val, "year": year})

    return pd.DataFrame.from_records(records, columns=["ori", "year"])

def filter_once_yr(df_rape: pd.DataFrame, start_year=1985, end_year=2023) -> pd.DataFrame:
    records = []
    target_months = [12]
    for year in range(start_year, end_year + 1):
        # Columns for target months
        target_cols = [f'y{year}_{m}' for m in target_months if f'y{year}_{m}' in df_rape.columns]
        # Columns for other months
        other_cols = [col for col in df_rape.columns if re.match(rf'^y{year}_\d{{1,2}}$', col) and col not in target_cols]
        if not target_cols or not other_cols:
            continue

        # Mask: target months < 0 and other months == 0
        mask = (df_rape[target_cols] > 0).all(axis=1) & (df_rape[other_cols] == 0).all(axis=1)
        matching_oris = df_rape.loc[mask, "ori"]

        for ori_val in matching_oris:
            records.append({"ori": ori_val, "year": year})

    return pd.DataFrame.from_records(records, columns=["ori", "year"])

def show_err(input_df:pd.DataFrame,err_info:pd.Series)->None:
    if err_info.empty:
        print("No records found where all year-month columns are zero.")
    else:
        year=err_info[1]
        year_cols = [col for col in input_df.columns if re.match(rf'^y{year}_\d{{1,2}}$', col)]
        print_row=input_df.loc[input_df["ori"] == err_info[0], ["ori"] + year_cols]
        print(print_row)
        print(str(print_row.iloc[:,1:].sum(axis=1).values))

def gen_full_df_yr(input_df:pd.DataFrame,err_df:pd.DataFrame,input_yr:int)->pd.DataFrame:
    # filter the err_df for the specific year
    err_pd_list=err_df.loc[err_df["year"]==input_yr].iloc[:,0].values
    year_cols = [col for col in input_df.columns if re.match(rf'^y{input_yr}_\d{{1,2}}$', col)]
    input_df=input_df.loc[~input_df["ori"].isin(err_pd_list)]
    full_df_yr=input_df.loc[:, ["ori"] + year_cols + ["X","Y"]]
    return full_df_yr

def transfrm_rate_yr(input_df:pd.DataFrame)->pd.DataFrame:
    df = input_df.copy()
    year_cols = [col for col in df.columns if re.match(r'^y\d{4}_\d{1,2}$', col)]
    df[year_cols] = df[year_cols].applymap(lambda x: max(x, 0))
    month_sum = df[year_cols].sum(axis=1)
    denom = month_sum.replace(0, 1)  # avoid division by zero
    df[year_cols] = df[year_cols].div(denom, axis=0)
    return df


pd.set_option('display.max_columns', None)




# Read Data
f_rape_list=get_f_list("rape","./data")
df_rape=pd.read_csv(f_rape_list[0][0])
df_pds =pd.read_csv("./data/PD_coord.csv")
df_rape=pd.merge(df_rape,df_pds,on="ori",how="left")


all_z_yr=filter_zero_yr(df_rape,2014,2023)
show_err(df_rape,all_z_yr.iloc[0])

neg_yr=filter_neg_yr(df_rape,2014,2023)
# No data for rape

qt_yr=filter_qt_yr(df_rape,2014,2023)
show_err(df_rape,qt_yr.iloc[0])

bi_yr=filter_bi_yr(df_rape,2014,2023)
# No data for rape

once_yr=filter_once_yr(df_rape,2014,2023)
show_err(df_rape,once_yr.iloc[0])

err_df = pd.concat([all_z_yr, neg_yr, qt_yr, bi_yr, once_yr], ignore_index=True)

# get Full DataFrame for 2023
full_df_2023=gen_full_df_yr(df_rape,err_df,2023)
full_df_2023 = full_df_2023.dropna()
full_df_2023 = full_df_2023[~full_df_2023['ori'].str.startswith(('AK', 'HI'))]

rate_full_df_2023=transfrm_rate_yr(full_df_2023)

# Train model for 2023 data
#X_scale, y_raw=SEKNN.data_scaler(rate_full_df_2023.loc[:,["y2023_1","X","Y"]], target_col='y2023_1')
X_scale, y_raw=SEKNN.data_scaler(rate_full_df_2023.iloc[:,1:], target_col='y2023_1')

ratio_list = [x for x in np.arange(0.0,1.1,0.1)]
k_list = [x for x in range(2, 20, 1)]
n_reps = 500
cycle_no = 0
df_results = SEKNN.run_simulation(n_reps, X_scale, y_raw, ratio_list, k_list,cycle_no)
SEKNN.draw_boxplot(df_results,10)