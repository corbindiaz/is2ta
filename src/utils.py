import numpy as np
import pandas as pd

## helper functions

def skate_processing(dict):
    '''Extract geometry information from dictionaries outputed by SKATE.
    '''
    list = dict['features']

    df = pd.DataFrame(list).rename(columns={'type':'type_0'})
    details_df = df.geometry.apply(pd.Series)
    data = pd.concat([df.drop(columns = ['geometry']), details_df], axis = 1)
    
    data_clean = data.drop(columns = ['type_0', 'properties', 'type'])

    return data_clean

def meanline_processing(dict):
    '''Extract coordinate information from meanline dictionaries outputed by SKATE.
    '''
    return np.stack(skate_processing(dict).to_numpy()[:,1])

def get_segment_avgs(segment_data):
    '''Get segment centroids of each segment.
    
    :segment_data: skate_processing(segments.json)
    
    :return: array of [x_centroid, y_centroid] for each segment'''

    segments = segment_data['coordinates']
    return np.array([np.mean(segment, axis=0) for segment in segments])


def cluster_traces(traceline_data, D):
    L = traceline_data.shape[0]
    intercepts = np.zeros((L,))
    for idx, line in enumerate(traceline_data):
        intercepts[idx] = line[0] * (0 - line[1]) + line[2]

    labels = -np.ones(L, dtype=int)

    label = 0

    for i in range(L):
        if labels[i] != -1:
            continue

        labels[i] = label
        stack = [i]

        while stack:
            j = stack.pop()

            neighbors = np.where(
                np.abs(intercepts - intercepts[j]) <= D
            )[0]

            for k in neighbors:
                if labels[k] == -1:
                    labels[k] = label
                    stack.append(k)

        label += 1

    return labels
