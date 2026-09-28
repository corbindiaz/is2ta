import time
import json
import ast
import cv2
import traceback
import pandas as pd
from src.is2ta import is2ta
from src.meanline import pivot_ml
from src.visualization import image_load, image_overlay
    
data = pd.read_csv('SKATE_data/SKATE_web_data.csv')
for i, row in data.iloc[:, :].iterrows():
    print('Image:', str(i))
    print('Code:', row['code'])
    segments = ast.literal_eval(row['segments'])
    meanlines = ast.literal_eval(row['meanlines'])

    try:
        start = time.perf_counter()
        print(row['image_path'])
        img = cv2.imread('SKATE_Data/'+row['image_path'], cv2.IMREAD_GRAYSCALE)

        x, Y, Y_, _, min = is2ta(segments,
                                meanlines,
                                iterations = 1,
                                meanline_func = pivot_ml
                                )
        elapsed = time.perf_counter() - start
        print(f"IS2TA_runtime: {elapsed:.3f} s")
        print(x.shape, Y.shape, Y_.shape)

        try:
            img = image_load('SKATE_data/'+row['image_path'])
            image_overlay(x, Y, Y_, min, img, display = False, save = "plots/IS2TA_results/"+row['code']+'_new')
            print('Image overlay successfully saved.')
        except Exception as e:
            print(f'**Error in Creating Image Overlay, Image Overlay Skipped: {e}')
    except Exception as e:
        print(f'**Error in IS2TA, image skipped: {e}')
        traceback.print_exc()