from json.decoder import NaN
import re
from statistics import correlation

import requests
import os
import statistics
import numpy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime
from datetime import datetime, timedelta
from numpy.ma.core import indices
from pathlib import Path

# Where to find the input files
input_directory = '../SensingFiles/KMI_2/'
output_directory = '../GeneratedOutput/KMI_2/'
file_extenstion = '.csv'
#Look at https://geo.irceline.be/sos/api/v1/timeseries/ to get updated IDs for the sensors
# File from sensors to be parsed
filename = "sensordata_2026_01_26.csv"
#filename = "sensordata2_2025_12_31.csv"

targets = ['Ozon_value(mV)', 'NO2_value(mV)', 'PM10.0_AVG_PPM', 'PM1.0_AVG_PPM', 'PM2.5_AVG_PPM', 'CO2(ppm)', 
           'BME68X_PRES(hPa)', 'BME68X_HUM(%RH)', 'BME68X_TEMP(*C)', 'BME68X_VOC(kOhm)', 'Lux', 'UVA', 'UVB', 'UVC']
UTC_MINIMAL = 1735686000 # corresponds to 2025-01-01-00:00:00
#uncomment the right station below to get the right pollutants
#uccle
pollutants = {'Ozon_ref(mV)': '6625', 'NO2_ref(mV)': '6622', 'PM10_ref(PPM)': '6626', 'PM2.5_ref(PPM)': '6627' }
#Sint-Pieters-Leeuw
# pollutants = {'Ozon_ref(mV)': '6719', 'NO2_ref(mV)': '6718', 'PM10_ref(PPM)': '6626', 'PM2.5_ref(PPM)': '6627' }
"""------------------------------------------------------------------------------------"""
def load_sensor_data(bestandsnaam):
    try:
        df = pd.read_csv(bestandsnaam, sep=',', engine='python', index_col=False)
        df.columns = df.columns.str.strip()
        print(f"\n📊 File '{bestandsnaam.name}' contains {df.shape[0]} rows and {df.shape[1]} cols.")

        #we have to invert the polarity of the gas sensors
        #df['Ozon_value(mV)'] = -df['Ozon_value(mV)']
        #df['NO2_value(mV)'] = -df['NO2_value(mV)']
        return df

    except FileNotFoundError:
        print(f"❌ Fout: Het bestand '{bestandsnaam}' werd niet gevonden.")
        return None
    except Exception as e:
        print(f"❌ Er is een onverwachte fout opgetreden: {e}")
        return None
"""------------------------------------------------------------------------------------"""
def plot_polluenten(output_directory, df):
    ylabels_pollutants = ['mV','mV','PPM','PPM']
    ylabels_meteo = ['hPa', '%RH', '*C', 'Lx']
    data = numpy.array(df.values)
    # Check welke kolommen daadwerkelijk in de dataset zitten
    targets_pollutants = ['Ozon_value(mV)', 'NO2_value(mV)', 'PM10.0_AVG_PPM', 'CO2(ppm)']
    targets_meteo = ['BME68X_PRES(hPa)','BME68X_HUM(%RH)', 'BME68X_TEMP(*C)','Lux']

    # plot air pollutants
    indices = df.columns.get_indexer(targets_pollutants)
    fig, axes = plt.subplots(len(indices), 1, figsize=(12, 10), sharex=True)
    # Als er maar 1 grafiek is, zorg dat axes een lijst is
    if len(indices) == 1: axes = [axes]

    for i, cols in enumerate(indices):
        # We plotten elke stof in een eigen kleur, data[250:, indices[i]]
        kleuren = ['purple', 'orange', 'green', 'blue']
        axes[i].plot(df['UTC_TIMESTAMP'][250:],df[targets_pollutants[i]][250:], color=kleuren[i % 4], linewidth=0.7)
        axes[i].set_title(f"{df.columns[indices[i]]}")
        axes[i].grid(True, alpha=0.3)
        axes[i].set_ylabel(ylabels_pollutants[i])

    plt.xlabel("Date & Time")
    plt.tight_layout()
    plt.savefig(f'{output_directory}/polluents.pdf')
    plt.show()
    #plot meteo data
    indices = df.columns.get_indexer(targets_meteo)
    fig, axes = plt.subplots(len(indices), 1, figsize=(12, 10), sharex=True)
    # Als er maar 1 grafiek is, zorg dat axes een lijst is
    if len(indices) == 1: axes = [axes]

    for i, cols in enumerate(indices):
        # We plotten elke stof in een eigen kleur, data[250:, indices[i]]
        kleuren = ['purple', 'orange', 'green']
        axes[i].plot(df['UTC_TIMESTAMP'][250:],df[targets_meteo[i]][250:], color=kleuren[i % 3], linewidth=0.7)
        axes[i].set_title(f"{df.columns[indices[i]]}")
        axes[i].grid(True, alpha=0.3)
        axes[i].set_ylabel(ylabels_meteo[i])

    plt.xlabel("Date & Time")
    plt.tight_layout()
    plt.savefig(f'{output_directory}/meteo_data.pdf')
    plt.show()
"""------------------------------------------------------------------------------------"""
def recover_time(output_directory, file, df):
    df['DATE_DT'] = df['DATE'] + ' ' + df['TIME']
    #df['GPS_TIMESTAMP'] = pd.to_datetime(df['DATE_DT'], format='%Y/%m/%d %H:%M:%S', errors='coerce')
    df['GPS_TIMESTAMP'] = pd.to_datetime(df['DATE_DT'], yearfirst=True, errors='coerce')
    # convert to UTC values
    df['UTC'] = df['GPS_TIMESTAMP'].astype('int64') // 10 ** 9
    # now correct the UTC times based on the ms times
    # divide SYS_MILLIS_TIME (ms) by 1000 to get on a second basis
    df['TIME_SEC'] = df['SYS_MILLIS_TIME (ms)']/1000
    # compute the delta between TIME_SEC, which must be positive
    df['TIME_SEC_STEP'] = df['TIME_SEC'].diff()
    df.loc[0,'TIME_SEC_STEP']=0
    df['TIME_SEC_STEP'] = df['TIME_SEC_STEP'].astype(int)
    # store_file(output_directory, 'UTC_added', df)

    # all timings must incremental
    neg_incr_found = True
    median_inc = statistics.median(df['TIME_SEC_STEP'])
    while neg_incr_found:
        time_sec_neg_step = numpy.where(df['TIME_SEC_STEP'] <0)[0]
        if (len(time_sec_neg_step)>0):
            highest_index = time_sec_neg_step[len(time_sec_neg_step)-1]
            for i in range(highest_index,-1,-1):
                df.loc[i,'TIME_SEC'] = df.loc[i+1,'TIME_SEC']-median_inc
        else:
            neg_incr_found = False
            print("Timestamps are now incremental")
        df['TIME_SEC_STEP'] = df['TIME_SEC'].diff()
        df.loc[0, 'TIME_SEC_STEP'] = 0
        df['TIME_SEC_STEP'] = df['TIME_SEC_STEP'].astype(int)
    # store_file(output_directory, 'Time_sec_incremental', df)

    #correct the first missing times from the GPS
    utc_valid_indices = numpy.where(df['UTC']>=UTC_MINIMAL)[0]
    if len(utc_valid_indices)>0:
        start_index = utc_valid_indices[0]
        #if our first index does not equal the zero index we have to recompute the missing times
        if start_index>0:
            for i in range(start_index,-1,-1): 
                df.loc[i,'UTC']=df.loc[i+1,'UTC'] - df.loc[i,'TIME_SEC_STEP']
    print("First missing times from GPS have been corrected")

    # max_iter = 200
    # iter_count = 0

    # #iterate to correct the UTC timestamps as long as negative deltas are found
    # neg_delta_found = True
    # while neg_delta_found and iter_count < max_iter:
    #     iter_count += 1
    #     # compute UTC time differences
    #     df['UTC_STEP'] = df['UTC'].diff()
    #     # replace the NaNs with 0
    #     indices_ = numpy.where(df['UTC_STEP'].isna())[0]
    #     df.loc[indices_, 'UTC_STEP'] = 99999
    #     df['UTC_STEP'] = df['UTC_STEP'].astype('int64')
    #     # search for timestep discrepancies
    #     # first search where time evolution is lower than  0, we cannot backwards in time
    #     indices_ = numpy.where(df['UTC_STEP'] < 1)[0]
    #     if len(indices_) == 0:
    #         neg_delta_found = False
    #         print("Negative deltas have been corrected")
    #     else:
    #         # correct these times based on the df['TIME_SEC_STEP']
    #         for n in indices_:
    #             df.loc[n, 'UTC'] = int(df.loc[n - 1, 'UTC']) + int(df.loc[n, 'TIME_SEC_STEP'])
    # # store_file(output_directory, 'Neg_delta corrected', df)

    # pos_delta_found = True
    # while pos_delta_found and iter_count < max_iter:
    #     iter_count += 1
    #     # compute UTC time differences
    #     df['UTC_STEP'] = df['UTC'].diff()
    #     # replace the NaNs with 0
    #     indices_ = numpy.where(df['UTC_STEP'].isna())[0]
    #     df.loc[indices_, 'UTC_STEP'] = 0
    #     df['UTC_STEP'] = df['UTC_STEP'].astype('int64')
    #     # search for timestep discrepancies
    #     # first search where time evolution is lower than  0, we cannot backwards in time
    #     indices_ = numpy.where(df['UTC_STEP'] > 100)[0]
    #     if len(indices_) == 0:
    #         pos_delta_found = False
    #         print("Positive deltas have been corrected")
    #     else:
    #         # correct these times based on the df['TIME_SEC_STEP']
    #         # print(f"Length of indices: {len(indices_)}")
    #         for n in indices_:
    #             df.loc[n, 'UTC'] = int(df.loc[n - 1, 'UTC']) + int(df.loc[n, 'TIME_SEC_STEP'])
    # # store_file(output_directory, 'Pos_delta corrected', df)

    # Convert to numpy arrays for extremely fast iteration
    utc_values = df['UTC'].values
    time_sec_steps = df['TIME_SEC_STEP'].values
    
    for i in range(1, len(utc_values)):
        step = utc_values[i] - utc_values[i-1]
        
        # If the UTC step is negative, missing, or leaps forward by more than 100s
        if pd.isna(step) or step < 1 or step > 3600:
            
            # Enforce a valid time step. If TIME_SEC_STEP is also corrupted/spiking, 
            # fall back to the median step (e.g., 10 or 11) to prevent the 2031 jump.
            safe_step = time_sec_steps[i]
            if safe_step < 1 or safe_step > 3600:
                safe_step = median_inc
                
            utc_values[i] = utc_values[i-1] + safe_step
            
    # Write the corrected values back to the DataFrame
    df['UTC'] = utc_values
    
    # Recompute the final UTC steps just for verification
    df['UTC_STEP'] = df['UTC'].diff().fillna(0).astype('int64')
    
    # Compute final UTC timestamps
    df['UTC_TIMESTAMP'] = pd.to_datetime(df['UTC'], utc=True, unit='s')
    return df
"""------------------------------------------------------------------------------------"""
def average_per_hour(df):
    #find the start of the hours so we can synchronize with irceline
    #every hour starts at a multiple of 3600 seconds
    hour_multiples = round(df['UTC']/ 3600-0.5)
    #compute the locations when the hours do increment
    hour_inc = hour_multiples.diff()
    hour_inc.loc[0]=1 #reset the first one to 1
    # Find the indices where the hours do change
    indices_ = numpy.where(hour_inc > 0)[0]
    indices_ = np.append(indices_, len(df['UTC']) - 1)
    #now compute the averages between 2 indices, store the hour multiple in a new table
    table_names = ['UTC','TIMESTAMP','T_IRCELINE']
    table_names = np.append(table_names,targets)
    row_depth = len(indices_) - 1
    averaged = np.zeros((row_depth,len(table_names)))
    averaged = pd.DataFrame(averaged, index=range(row_depth),columns=table_names)
    averaged['UTC'] = [0]*row_depth

    averaged['UTC'] = averaged['UTC'].astype('int64')
    averaged['TIMESTAMP'] = averaged['TIMESTAMP'].astype('int64')
    averaged['T_IRCELINE'] = averaged['T_IRCELINE'].astype('int64')
    for i in range(3,len(table_names)):
        averaged[table_names[i]] = [0]*row_depth
        averaged[table_names[i]] = averaged[table_names[i]].astype('float64')

    for n in range(row_depth):
        averaged.loc[n,'UTC']=df['UTC'][indices_[n]]-df['UTC'][indices_[n]]%3600
        averaged.loc[n,'TIMESTAMP'] = pd.to_datetime(averaged.loc[n,'UTC'], utc=True, unit='s')
        averaged.loc[n,'T_IRCELINE'] = pd.to_datetime(averaged.loc[n, 'UTC'], utc=True, unit='s').isoformat()

    for i in range(len(targets)):
        for n in range(row_depth):
            #compute from index indices[n] to indices[n+1]-1
            sum_ = np.sum(df[targets[i]][indices_[n]:indices_[n + 1] - 1])
            averaged.loc[n,targets[i]]=(sum_ / (indices_[n + 1] - indices_[n])).astype('float64')

    return averaged
"""------------------------------------------------------------------------------------"""
def obtain_start_stop_time(df):
    t_start = df['T_IRCELINE'][0]
    t_end = df['T_IRCELINE'][len(df['T_IRCELINE'])-1]
    return t_start + '/' + t_end
"""------------------------------------------------------------------------------------"""
def download_irceline(df):
    all_dataframes = []
    timespan = obtain_start_stop_time(df) # example"2025-12-31T00:00:00/2026-01-05T09:00:00"
    base_url = "https://geo.irceline.be/sos/api/v1/timeseries/"
    headers = {'User-Agent': 'Mozilla/5.0'}

    print(f"Downloading data between timestamps {timespan}")

    for name, ts_id in pollutants.items():
        print(f"Obtaining {name} (ID: {ts_id}) from Irceline\n")
        url = f"{base_url}{ts_id}/getData"

        try:
            response = requests.get(url, params={"timespan": timespan}, headers=headers, verify=False)
            response.raise_for_status()

            values = response.json().get('values', [])
            if values:
                temp_df = pd.DataFrame(values)
                temp_df.columns = ['timestamp', name]
                temp_df['timestamp'] = pd.to_datetime(temp_df['timestamp'], unit='ms')

                # Set timestamp as index to make merging easier
                temp_df.set_index('timestamp', inplace=True)
                all_dataframes.append(temp_df)
            else:
                print(f"oops: no data for {name} could be downloaded")

        except Exception as e:
            print(f"Error with {name}: {e}")

    if all_dataframes:
        # 'outer' join ensures that we do not lose data if a sensor measures more often than another
        df_irceline = pd.concat(all_dataframes, axis=1, join='outer').sort_index().reset_index()
        result_df = pd.concat([df, df_irceline], axis=1)
        return result_df
    else:
        print("No data could be downloaded.")
        return 0
"""------------------------------------------------------------------------------------"""
def plot_combined(output_directory,df_average, df_irceline):
    """Maakt de grafieken voor Ozon, NO2 en PM10 op basis van de index."""
    ylabels = ['mV','mV','PPM']
    kleuren = ['purple', 'orange']
    indices_ = df_average.columns.get_indexer(targets)
    #fig, axes = plt.subplots(len(indices), 1, figsize=(12, 10), sharex=True)
    # Als er maar 1 grafiek is, zorg dat axes een lijst is
    #if len(indices) == 1: axes = [axes]
    # only plot the first n irceline points
    max_len = len(df_irceline['Ozon_value(mV)'])
    #if len(df_irceline[Ozon_value(mV)])<len(df_average['Ozon_value(mV)']):
    #    max_len = len(df_irceline[Ozon_value(mV)])

    for i, cols in enumerate(indices_):
        # We plotten elke stof in een eigen kleur, data[250:, indices[i]]
        fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        axes[0].plot(df_average['TIMESTAMP'][2:max_len],df_average[targets[i]][2:max_len], color=kleuren[0], linewidth=0.7)
        axes[0].set_title(f"Measurements PCB: {df_average.columns[indices_[i]]}")
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylabel(ylabels[i])
        axes[1].plot(df_average['TIMESTAMP'][2:max_len], df_irceline[targets[i]][2:max_len], color=kleuren[1], linewidth=0.7)
        axes[1].set_title(f"Measurements Irceline")#: {df_irceline.columns[indices[i]]}")
        axes[1].grid(True, alpha=0.3)
        axes[1].set_ylabel(ylabels[i])
        plt.xlabel("Date & Time")
        plt.tight_layout()
        plt.savefig(f'{output_directory}/{targets[i]}.pdf')
        plt.show()
"""------------------------------------------------------------------------------------"""
def list_files(directory):
    # path = Path(directory)
    # files = []
    # # List all files and directories
    # for entry in path.iterdir():
    #     new_path = directory + entry.name
    #     if entry.is_dir():
    #         new_path = new_path + '/'
    #         files.extend(list_files(new_path))

    # files.extend([f for f in path.iterdir() if f.is_file()])    
    path = Path(directory)
    files = []

    # Controleer of het pad bestaat om crashes te voorkomen
    if not path.exists():
        return files

    for entry in path.iterdir():
        if entry.is_dir():
            # Gebruik het 'entry' object direct voor de recursie
            files.extend(list_files(entry))
        elif entry.is_file():
            # Controleer of het bestand eindigt op .csv (case-insensitive)
            if entry.suffix.lower() == '.csv':
                # Voeg het volledige pad toe als string (of houd het als Path object)
                files.append(entry)
    return files
"""------------------------------------------------------------------------------------"""
def create_output_directories(input_directory, output_directory, input_files):
    input_path = Path(input_directory).resolve()
    output_path = Path(output_directory).resolve()

    output_directories = []

    for file in input_files:
        file = Path(file).resolve()

        # Get relative path from input root
        relative_path = file.relative_to(input_path)

        # Remove .csv extension and build output dir
        output_dir = output_path / relative_path.with_suffix('')

        output_dir.mkdir(parents=True, exist_ok=True)
        output_directories.append(str(output_dir))

    return output_directories
"""------------------------------------------------------------------------------------"""
def store_cleaned_source_files(output_directory, file, data):
    #clean out GPS data, write zeros instead of actual locations
    data_save = data.copy()
    data_save.loc[:,'GPS_LAT'] = 0
    data_save.loc[:,'GPS_LON'] = 0
    data_save.loc[:,'GPS_ALT(m)'] = 0

    outputfile = output_directory + '/' +  file
    print(f"Writing file to {outputfile}")
    #store this to file
    data_save.to_csv(outputfile,
              sep=',',  # Use commas instead of semicolons
              index=False)
              #encoding='utf-8-sig',  # Ensures special characters show up correctly in Excel
              #columns=['A', 'B'])
"""------------------------------------------------------------------------------------"""
def store_file_csv(output_directory, file_name, data):
    # Splits 'data.csv' into ('data', '.csv') or 'custom_name' into ('custom_name', '')
    root, ext = os.path.splitext(file_name)
    csv_file = f"{root}.csv"
    outputfile = os.path.join(output_directory, csv_file)

    print(f"Writing file to {outputfile}")
    data.to_csv(outputfile, sep=',', index=True)
"""------------------------------------------------------------------------------------"""
def store_file(output_directory, file_name, data):
    # Splits 'data.csv' into ('data', '.csv') or 'custom_name' into ('custom_name', '')
    root, ext = os.path.splitext(file_name)
    excel_file = f"{root}.xlsx"
    outputfile = os.path.join(output_directory, excel_file)

    print(f"Writing file to {outputfile}")
    data.to_excel(outputfile, index=False)
"""------------------------------------------------------------------------------------"""
def recover_date(output_directory, file_name, data):
    # Extract correct start date from filename, ex: sensordata_2025_12_31.csv
    match = re.search(r'(\d{4})_(\d{2})_(\d{2})', file_name)
    if not match:
        raise ValueError("Filename does not contain valid date format YYYY_MM_DD")

    year, month, day = map(int, match.groups())
    current_date = datetime(year, month, day)

    print(f"Using start date from filename: {current_date.date()}")

    # Convert to seconds for easier comparison
    data['TIME_SEC'] = pd.to_datetime(data['TIME'], format='%H:%M:%S', errors='coerce').dt.hour * 3600 + \
                       pd.to_datetime(data['TIME'], format='%H:%M:%S', errors='coerce').dt.minute * 60 + \
                       pd.to_datetime(data['TIME'], format='%H:%M:%S', errors='coerce').dt.second

    # Build correct date column
    correct_dates = []
    previous_time = None

    for idx, row in data.iterrows():

        current_time = row['TIME_SEC']
        current_date_raw = str(row['DATE'])  # original GPS date string

        if pd.isna(current_time):
            # If time invalid, keep current date
            correct_dates.append(current_date.date())
            continue

        if previous_time is not None:
            # Detect real midnight rollover
            if (
                previous_time > 23 * 3600 and               # after 23:00
                current_time < 1 * 3600 and                 # before 01:00
                current_time < previous_time and            # time decreased
                not current_date_raw.startswith("80/")      # GPS signal not invalid
            ):
                current_date += timedelta(days=1)
                print(f"Midnight rollover detected at index {idx}, new date: {current_date.date()}")

        correct_dates.append(current_date.date())
        previous_time = current_time

    data['CORRECT_DATE'] = correct_dates
    data.drop(columns=['TIME_SEC'], inplace=True)   # TIME_SEC is used in recover time fn, drop it here to avoid confusion
    return data
"""------------------------------------------------------------------------------------"""
def reformat_date(data):
    corrected_date_col = []

    for raw_date in data['DATE']:
        raw_date = str(raw_date)

        if raw_date.startswith("80/"):
            corrected_date_col.append(raw_date)
            continue

        try:
            part1, part2, part3 = raw_date.split("/")

            # part1 = YY → make it 20YY
            corrected_year = "20" + part1.zfill(2)

            # part3 = 20DD → make it DD
            corrected_day = part3[-2:]

            corrected_date = f"{corrected_year}/{part2}/{corrected_day}"
            corrected_date_col.append(corrected_date)

        except Exception:
            corrected_date_col.append(raw_date)

    data['DATE'] = corrected_date_col
    return data
"""------------------------------------------------------------------------------------"""
def plot_all_pollutants_combined(output_directory, list_of_average_dfs):
    # Combine all dataframes into one big dataframe
    combined_df = pd.concat(list_of_average_dfs, keys=range(len(list_of_average_dfs)),
        names=['source_df']).reset_index(level='source_df').reset_index(drop=True)

    # Sort by timestamp to make the graph clean
    combined_df = combined_df.sort_values(by="UTC_TIMESTAMP")
    start_date = pd.Timestamp("2025-12-01", tz="UTC")
    end_date = pd.Timestamp("2026-02-28 23:59:59", tz="UTC")

    combined_df = combined_df[
        (combined_df['UTC_TIMESTAMP'] >= start_date) &
        (combined_df['UTC_TIMESTAMP'] <= end_date)
    ]
    store_file_csv(output_directory, 'combined_data', combined_df)
    # --- OUTLIER FILTERING ---

    # O3 and NO2 must be > -150
    if 'Ozon_value(mV)' in combined_df.columns:
        combined_df.loc[combined_df['Ozon_value(mV)'] <= -50, 'Ozon_value(mV)'] = None

    if 'NO2_value(mV)' in combined_df.columns:
        combined_df.loc[combined_df['NO2_value(mV)'] <= -50, 'NO2_value(mV)'] = None

    # PM10 must be < 500
    if 'PM10.0_AVG_PPM' in combined_df.columns:
        combined_df.loc[combined_df['PM10.0_AVG_PPM'] >= 500, 'PM10.0_AVG_PPM'] = None

    # CO2 must be > 300
    if 'CO2(ppm)' in combined_df.columns:
        combined_df.loc[combined_df['CO2(ppm)'] <= 300, 'CO2(ppm)'] = None

    targets_pollutants = [
        'Ozon_value(mV)',
        'NO2_value(mV)',
        'PM10.0_AVG_PPM',
        'CO2(ppm)'
    ]

    ylabels = ['mV', 'mV', 'PPM', 'PPM']
    colors = ['purple', 'orange', 'green', 'blue']

    fig, axes = plt.subplots(len(targets_pollutants), 1, figsize=(14, 12), sharex=True)

    # If only 1 pollutant exists
    if len(targets_pollutants) == 1:
        axes = [axes]

    for i, pollutant in enumerate(targets_pollutants):
        if pollutant in combined_df.columns:
            axes[i].plot(
                combined_df['UTC_TIMESTAMP'],
                combined_df[pollutant],
                color=colors[i],
                linewidth=0.8
            )
            axes[i].set_title(f"Combined Data: {pollutant}")
            axes[i].set_ylabel(ylabels[i])
            axes[i].grid(True, alpha=0.3)

    plt.xlabel("Date & Time")
    plt.tight_layout()
    plt.savefig(f"{output_directory}/combined_pollutants_all_files.pdf")
    plt.show()
"""------------------------------------------------------------------------------------"""
def plot_combined(combined_df, output_directory):
        # O3 and NO2 must be > -150
    if 'Ozon_value(mV)' in combined_df.columns:
        combined_df.loc[combined_df['Ozon_value(mV)'] <= -50, 'Ozon_value(mV)'] = None

    if 'NO2_value(mV)' in combined_df.columns:
        combined_df.loc[combined_df['NO2_value(mV)'] <= -50, 'NO2_value(mV)'] = None

    # PM10 must be < 500
    if 'PM10.0_AVG_PPM' in combined_df.columns:
        combined_df.loc[combined_df['PM10.0_AVG_PPM'] >= 500, 'PM10.0_AVG_PPM'] = None

    # CO2 must be > 300
    if 'CO2(ppm)' in combined_df.columns:
        combined_df.loc[combined_df['CO2(ppm)'] <= 300, 'CO2(ppm)'] = None

    targets_pollutants = [
        'Ozon_value(mV)',
        'NO2_value(mV)',
        'PM10.0_AVG_PPM',
        'CO2(ppm)'
    ]

    ylabels = ['mV', 'mV', 'PPM', 'PPM']
    colors = ['purple', 'orange', 'green', 'blue']

    fig, axes = plt.subplots(len(targets_pollutants), 1, figsize=(14, 12), sharex=True)

    # If only 1 pollutant exists
    if len(targets_pollutants) == 1:
        axes = [axes]

    for i, pollutant in enumerate(targets_pollutants):
        if pollutant in combined_df.columns:
            axes[i].plot(
                combined_df['UTC_TIMESTAMP'],
                combined_df[pollutant],
                color=colors[i],
                linewidth=0.8
            )
            axes[i].set_title(f"Combined Data: {pollutant}")
            axes[i].set_ylabel(ylabels[i])
            axes[i].grid(True, alpha=0.3)

    plt.xlabel("Date & Time")
    plt.tight_layout()
    plt.savefig(f"{output_directory}/combined_pollutants_all_files.pdf")
    plt.show()
"""------------------------------------------------------------------------------------"""
def main():
    # 2. Data inladen
    files = list_files(input_directory)
    print(files)
    output_directories = create_output_directories(input_directory, output_directory, files)
    print(output_directories)    

    all_data = []
    all_average_data = []

    for i in range(len(files)):
        data = load_sensor_data(files[i])
        if data is not None:
            print('Reformating date columnn')
            data = reformat_date(data)
            # store_file(output_directories[i], 'date_reformated', data)
            print('Recovering missing time records')
            time_receovered_data = recover_time(output_directories[i], files[i].name, data)
            store_file_csv(output_directories[i], 'time_recovered', time_receovered_data)
            print('Computing averages per hour')
            average_data = average_per_hour(time_receovered_data)
            # store_file_csv(output_directories[i], 'averages_per_hour', average_data)
            all_data.append(time_receovered_data)
            print('Downloading corresponding timed data from Irceline')
            ircel_data = download_irceline(average_data)
            store_file_csv(output_directories[i], 'average_data', ircel_data)
            # Check if the result is actually a DataFrame before appending
            if isinstance(ircel_data, pd.DataFrame):
                all_average_data.append(ircel_data)
            else:
                print(f"Warning: Irceline download returned {type(ircel_data)} instead of DataFrame.")
            # print('Plotting data')
            # plot_polluenten(output_directories[i], time_receovered_data)
            # plot_combined(output_directories[i], average_data, ircel_data)
        print("\n================================================================\n\n")
    # print('Plotting combined data from all files')
    # plot_all_pollutants_combined(output_directory, all_data)
    if len(all_average_data)>0:
        combined_df = pd.concat(all_data, ignore_index=True)
        average_df = pd.concat(all_average_data, ignore_index=True)
    else:
        print("No average dataframes to combine.")
    store_file_csv(output_directory, 'combined_data_all_files', combined_df)
    store_file_csv(output_directory, 'average_data_all_files', average_df)
"""------------------------------------------------------------------------------------"""
# Dit zorgt ervoor dat de main() functie alleen draait als je dit script direct uitvoert
if __name__ == "__main__":
    main()