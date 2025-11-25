import pandas as p
import json
import io

dtype_definitions = {
    'stay_id': 'Int32',
    'caregiver_id': 'Int32',
    'itemid': 'Int32',
    'valuenum': 'float64',  # Assuming valuenum can be non-integer
    'warning': 'float64',
    'caregiver_id' : 'Int32'
    # 'charttime' is left out here because we handle it separately below
}


dato = p.read_csv("PreliminaryDataTransform.csv", dtype=dtype_definitions)
charto = p.read_csv("chartevents.csv", dtype=dtype_definitions)

print("Before")
print(len(charto))

allowedIds = [226737,226738,226739,226743,226744,226745,226749,226751,226752,226753,226754,226755,226759,226760,226761,226762,226763,226764,226765,226766,226767,226768,226769,226770,226771,226772,226773,226774,226775,226776,226777,226778,226779,226780,220045,220050,220051,220052,220179,220180,220181,223761,223762,223763,223764,223765,223766,224166,224167,224192,224359,224643,224645,224646,224647,225309,225310,225312,226092,226094,226096,226329,227242,227243,227632,227634,228640,220059,220060,220061,220069,220074,220088,220125,220128,220765,223771,223772,223773,223775,224363,224659,224660,224842,226272,227066,227543,227546,227547,227549,227989,228872,228873,228874,228875,228876,229235,229236,228176,228177,228178,228179,228180,228181,228182,228183,228184,228185,224639,226183,226184,226512,226531,226707,226730,226846,227428]
NewCharto  = charto[charto['itemid'].isin(allowedIds)]

NewCharto['charttime'] = p.to_datetime(NewCharto['charttime'])
NewCharto['charttime'] = NewCharto['charttime'].dt.tz_localize('UTC')
NewCharto['charttime_unix'] = NewCharto['charttime'].apply(lambda x: int(x.timestamp()))

dato['dod'] = p.to_datetime(dato['dod'])
dato['dod'] = dato['dod'].dt.tz_localize('UTC')
dato['dod'] = dato['dod'].apply(lambda x: int(x.timestamp()))


print("after")
print(len(NewCharto))
 # Group the orders by product_id and aggregate the ENTIRE row into lists of dictionaries
# The .apply(lambda x: x.to_dict(orient='records')) captures all columns in x
NewDato = NewCharto.groupby('stay_id').apply(
    lambda x: x[['caregiver_id', 'charttime_unix', 'itemid', 'valuenum', 'valueuom', 'warning']].to_dict(orient='records')
).reset_index(name='stayId_chartData')

# Merge the main products DataFrame with the aggregated orders DataFrame
df_final = p.merge(dato, NewDato, on='stay_id', how='left')


first_entry_list = df_final.loc[0, 'stayId_chartData']

df_final.to_json('output_for_r.json', orient='records', indent=4)
