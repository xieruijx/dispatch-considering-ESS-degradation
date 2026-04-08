### Process the battery degradation data
import os
import pandas as pd
import re

class ProcessData(object):
    """
    ProcessData class for processing the battery degradation data
    """
    
    @staticmethod
    def process_ref_dchg(directory):
        """
        Process the reference discharge data to get the capacity data
        """

        all_dfs = []

        for filename in os.listdir(directory):
            if filename.endswith(".csv") and filename.startswith("rpt_cell"):
                print(f"Begin file {filename}")

                cell_match = re.search(r'cell_(\d+)', filename)
                if not cell_match:
                    continue
                cell_id = cell_match.group(1)
                
                file_path = os.path.join(directory, filename)
                df_file = pd.read_csv(file_path)
                mask = (df_file['Segment Key'] == 'ref_dchg') & (df_file['Segment Key'] != df_file['Segment Key'].shift(-1))
                df_filtered = df_file[mask].copy()
                df_filtered = df_filtered[['Capacity (Ah)', 'Num Cycles']]
                df_filtered['Cell Number'] = cell_id

                all_dfs.append(df_filtered)

                print(f"Finish file {filename}")

        df = pd.concat(all_dfs, ignore_index=True)

        return df
