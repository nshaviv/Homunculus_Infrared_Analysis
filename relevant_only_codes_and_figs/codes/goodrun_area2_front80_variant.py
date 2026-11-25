"""Re-create the 'smith_rear_front80' entry (front held at the paper's 80-deg values, Smith rear
through the Area-2 box centre). Run after area2_box_geometry.py, which rewrites the json."""
import json
p = 'area2_box_geometry.json'; d = json.load(open(p)); b = d['baseline_gpt_stl_ray']; s = d['smith_box_centre']; v = dict(s)
for k in ('front_latitude_deg', 'front_temperature_radius_cm', 'AREA2_FRONT_K_RADIAL', 'AREA2_FRONT_LOS_TO_RADIAL'): v[k] = b[k]
rear_r = s['front_temperature_radius_cm'] / s['front_to_back_temperature_radius_ratio']
v['front_to_back_temperature_radius_ratio'] = b['front_temperature_radius_cm'] / rear_r
q = v['AREA2_BACK_K_RADIAL'] / v['AREA2_FRONT_K_RADIAL']; tot = 1 / v['AREA2_FRONT_LOS_TO_RADIAL'] + q / v['AREA2_BACK_LOS_TO_RADIAL']
v.update(back_to_front_radial_ratio=q, back_LOS_fraction=(q / v['AREA2_BACK_LOS_TO_RADIAL']) / tot, back_temperature_radius_over_R1=rear_r / 2.7970595086102778e17)
d['smith_rear_front80'] = v; json.dump(d, open(p, 'w'), indent=1); print('ok', v['back_LOS_fraction'])
