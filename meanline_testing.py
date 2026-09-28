import ast
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt


from src.utils import meanline_processing
from src.meanline import sze_ml, hough_ml, pivot_ml
from src.visualization import make_meanline_metric_plot

web_data = pd.read_csv('SKATE_data/SKATE_web_data.csv')
meanline_data = web_data['meanlines'].apply(ast.literal_eval)
meanline_arrays = meanline_data.apply(meanline_processing)

meanline_data_arrays_sze = meanline_arrays.apply(lambda x: sze_ml(x)[0][:, 1:].reshape(-1, 2, 2))
meanline_data_arrays_pivot = meanline_arrays.apply(lambda x: pivot_ml(x)[0][:, 1:].reshape(-1, 2, 2))
meanline_data_arrays_hough = meanline_arrays.apply(lambda x: hough_ml(x)[0][:, 1:].reshape(-1, 2, 2))

for i, row in web_data.iterrows():
    try:
        make_meanline_metric_plot(meanline_arrays[i], meanline_data_arrays_sze[i], 'SKATE_data/SKATE_images/'+str(row['code']) + '.png')
        plt.savefig('plots/meanlines/SKATE_meanlines_compare_sze/' + str(row['code']) + '.png', bbox_inches='tight')
        plt.close()
        print('saved sze')

        make_meanline_metric_plot(meanline_arrays[i], meanline_data_arrays_pivot[i], 'SKATE_data/SKATE_images/'+str(row['code']) + '.png')
        plt.savefig('plots/meanlines/SKATE_meanlines_compare_pivot/' + str(row['code']) + '.png', bbox_inches='tight')
        plt.close()
        print('saved pivot')

        make_meanline_metric_plot(meanline_arrays[i], meanline_data_arrays_hough[i], 'SKATE_data/SKATE_images/'+str(row['code']) + '.png')
        plt.savefig('plots/meanlines/SKATE_meanlines_compare_hough/' + str(row['code']) + '.png', bbox_inches='tight')
        plt.close()
        print('saved hough')

    except Exception as e:
        print(f'Error on row {i}, code {row["code"]}: {e}')
        continue
