"""Check geometric alternatives for the reverse-grasp case, retaining failures."""
from panel import *

def run():
    env=environment()
    try:
        attach(env)
        probe=load(OUT/"planning/detour_0.json")
        # Prefer candidates with a different tool orientation, not just a change
        # of waypoint. A coarse envelope is not a certificate of reachability.
        for tilt,azimuth in [(45,-150),(45,-130),(51,-160),(58,-170),(45,-140)]:
            assert any(row[:4]==[tilt,azimuth,0.,.13] for row in probe["good"])
            s=Fixture(tilt=tilt,azimuth=azimuth)
            c=Settings(center=probe["center"],sidestep=.13,transfer=64)
            folder=OUT/f"alternates/{tilt}_{-azimuth}"
            result={}
            for mode in ["air","draw"]:
                try:
                    result[mode]=attempt(env,0,mode,"heart",s,c,folder/("0_"+mode),probe["cut"])
                except ValueError as e:
                    result[mode]=dict(aborted=str(e))
                    print(tilt,azimuth,mode,str(e),flush=True)
            dump(folder/"result_0.json",result)
    finally:
        env.close()

if __name__=="__main__":run()
