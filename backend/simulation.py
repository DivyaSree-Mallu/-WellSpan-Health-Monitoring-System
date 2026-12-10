"""Software-only demonstration scenarios, not physiological models."""
import random

def readings(patient_id, scenario):
    if scenario not in ('baseline','motion','stress'): raise ValueError('Unknown scenario')
    r=random.uniform
    stress=scenario=='stress'; motion=scenario=='motion'
    return {
      'vitals':dict(patient_id=patient_id,heart_rate=round(r(125,145) if stress else r(70,85),1),spo2=round(r(96,99),1),temperature=round(r(36.4,37.1),1)),
      'mobility':dict(patient_id=patient_id,accel_mean_g=1,accel_std_g=r(.2,.4) if motion else .03,accel_peak_g=1.6 if motion else 1.05,gyro_mean_dps=30 if motion else 2,gyro_std_dps=12 if motion else 1,tilt_deg=8,jerk_rms=.5 if motion else .03),
      'platform':dict(patient_id=patient_id,zone1=10 if stress else 20,zone2=35 if stress else 21,zone3=20,zone4=22,pulses=0,ppr=20,circumference=2,voltage=12,current=.5,mode='bed',occupancy='occupied')}
