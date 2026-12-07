import pandas as pd
from multiprocessing import Pool
from mecanum_sim_v9 import *
def job(a):
    m, s = a
    return dict(method=m, seed=s, orig=run_trial(m, SCENARIOS["normal"], s)["orig_task_err"])
if __name__ == "__main__":
    jobs = [(m, s) for m in ["C0","C1","C2","C2-S","C2-A","C3","C3-N","PID"] for s in range(101,121)]
    with Pool(12) as p:
        rows = p.map(job, jobs)
    df = pd.DataFrame(rows)
    print(df.groupby("method").orig.mean().round(2).to_string())
    df.to_csv("outputs/orig_task_err.csv", index=False)
