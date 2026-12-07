import glob
import pandas as pd
from oarsigrading.dataset.metadata.most import get_most_meta

most_meta = get_most_meta('MOST_meta')

img_paths = glob.glob('/data/net/datasets/MOST/preprocess_Knee_Radiographs_Tiulpin_png/**/*.png', recursive=True)
patient_ids = [x.split('/')[-1].split('_')[0] for x in img_paths]
visits = [x.split('/')[-1].split('_')[2] for x in img_paths]
sides = [1 if x.split('/')[-1].split('_')[3][:-4] == 'R' else 2 for x in img_paths]

files_df = pd.DataFrame({'fname': img_paths, 'ID': patient_ids, 'VISIT': visits, 'SIDE': sides})
files_df['ID'] = files_df['ID'].astype(str)
most_meta['ID'] = most_meta['ID'].astype(str)

most_meta = pd.merge(most_meta, files_df, on=['ID', 'SIDE', 'VISIT'])
print('MOST images matched:', len(most_meta))
most_meta.to_pickle('snapshots/most_meta.pkl', protocol=4)
print('Saved!')