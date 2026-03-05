# make_label_npz.py
import numpy as np
import pandas as pd

train_df = pd.read_csv('track2_train_mercaptionplus.csv')
test_df  = pd.read_csv('track3_train_mercaptionplus.csv')

# 用 openset 当 emo（先跑通评估流程）
train_corpus = {row['name']: {'emo': row['openset']} for _, row in train_df.iterrows()}
test_corpus  = {row['name']: {'emo': row['openset']} for _, row in test_df.iterrows()}

np.savez('label-6way.npz', train_corpus=train_corpus, test1_corpus=test_corpus)
print('✅ label-6way.npz 已生成（openset 当 emo）')