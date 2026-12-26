"""runner: run_joint.py fit|hold (cs_joint parses its own mode)"""
import sys, os; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); f = H + "/cs_joint.py"; sys.argv = [f] + sys.argv[1:]; exec(compile(open(f).read(), f, "exec"))
