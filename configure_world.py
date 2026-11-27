"""Set wind/wave parameters consistently in a VRX Classic SDF world."""
import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def configure(source,destination,wind_speed=0,wind_direction=270,wave_gain=.2,wave_period=5):
    if not all(math.isfinite(v) for v in [wind_speed,wind_direction,wave_gain,wave_period]):
        raise ValueError('Parameters must be finite')
    if wind_speed<0 or wave_gain<0 or wave_period<=0:raise ValueError('Invalid wind/wave parameters')
    tree=ET.parse(source)
    winds=tree.findall('.//plugin/wind_mean_velocity')
    waves=tree.findall('.//plugin/wave')
    if not winds or not waves:raise ValueError('Expected VRX Classic wind and wave plugins')
    for e in winds:e.text=str(wind_speed)
    for e in tree.findall('.//plugin/wind_direction'):e.text=str(wind_direction)
    for wave in waves:
        for name,value in [('gain',wave_gain),('period',wave_period)]:
            e=wave.find(name)
            if e is None:raise ValueError(f'Missing wave {name}')
            e.text=str(value)
    Path(destination).parent.mkdir(parents=True,exist_ok=True)
    tree.write(destination,encoding='utf-8',xml_declaration=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination')
    p.add_argument('--wind-speed',type=float,default=0);p.add_argument('--wind-direction',type=float,default=270)
    p.add_argument('--wave-gain',type=float,default=.2);p.add_argument('--wave-period',type=float,default=5)
    a=p.parse_args();configure(a.source,a.destination,a.wind_speed,a.wind_direction,a.wave_gain,a.wave_period)
