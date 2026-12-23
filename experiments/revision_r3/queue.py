# Simple resumable job queue: several workers take jobs from jobs.txt in order.
# A job line is "TAG VAR=value VAR=value ...". A job is done when out/TAG.json has "done": true.
# A lock file out/TAG.lock holds the worker's pid; a stale lock (dead pid) is taken over, and the run resumes.
import os, sys, json, subprocess, time
R2 = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(R2, "out"); os.makedirs(OUT, exist_ok=True)
jobfile = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R2, "jobs.txt")
def done(tag):
    p = os.path.join(OUT, tag + ".json")
    try: return json.load(open(p)).get("done", False)
    except Exception: return False
def alive(pid):
    try: os.kill(pid, 0); return True
    except Exception: return False
def claim(tag):
    lock = os.path.join(OUT, tag + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd); return True
    except FileExistsError:
        try: pid = int(open(lock).read().strip() or 0)
        except Exception: pid = 0
        if pid and alive(pid): return False
        os.remove(lock); return claim(tag)
tries = {}
while True:
    jobs = [l.split() for l in open(jobfile) if l.strip() and not l.startswith("#")]
    todo = [j for j in jobs if not done(j[0]) and tries.get(j[0], 0) < 2]
    if not todo: break
    ran = False
    for j in todo:
        if tries.get(j[0], 0) >= 2 or done(j[0]) or not claim(j[0]): continue
        tries[j[0]] = tries.get(j[0], 0) + 1
        env = dict(os.environ, R2_TAG=j[0], OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        env.update(dict(kv.split("=", 1) for kv in j[1:]))
        script = env.pop("SCRIPT", os.path.join(R2, "r2_exp.py"))
        with open(os.path.join(OUT, j[0] + ".log"), "a") as lg:
            subprocess.run([sys.executable, script], env=env, stdout=lg, stderr=subprocess.STDOUT)
        os.remove(os.path.join(OUT, j[0] + ".lock")); ran = True; break
    if not ran: time.sleep(30)
print("queue empty", flush=True)
