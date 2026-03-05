#!/usr/bin/env python3
"""单独跑 MELD 上 MultiLoRA 的评估，打印 hitrate，用于排查全 0 问题。"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 与 evaluation-scoreonly 相同的补丁与 import
import importlib.util
spec = importlib.util.spec_from_file_location("ev", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evaluation-scoreonly.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

modelname = "emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_20260224192"
process_root = f"output/results-meld/{modelname}"
print("process_root:", process_root)
print("exists:", os.path.exists(process_root))
if os.path.exists(process_root):
    print("npz files:", [f for f in os.listdir(process_root) if f.endswith(".npz")])
try:
    score1, score2, score3 = ev.main_zeroshot_scores(process_root, debug=True, inter_print=True)
    print("Result: score1=%s, score2=%s, score3=%s" % (score1, score2, score3))
except Exception as e:
    import traceback
    print("Error:", e)
    traceback.print_exc()
