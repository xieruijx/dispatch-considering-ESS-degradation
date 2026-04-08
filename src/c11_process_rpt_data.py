### Process the raw rpt_data to get the capacity data
from utils.process_data import ProcessData

directory = 'data/raw/LFPdata/rpt_data/'
output_directory = 'data/processed/'
df = ProcessData.process_ref_dchg(directory)
df.to_csv('data/processed/ref_dchg.csv', index=False)
