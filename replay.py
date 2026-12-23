"""Rebuild and check tables and figures from saved held-out scores, offline."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import shutil
import subprocess
import sys
import tempfile
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT/'Supplementary_Data.zip'
EXPECTED='0b9dbad7fca4d5f85331409298a34fbd0a38a7a0d413c08d461405461145b290'


def read(name):
    with ZipFile(ARCHIVE) as z, z.open(name+'.csv') as f:
        return pd.read_csv(f)


def compare(file, keys, tolerance=1e-8):
    expected=read(file.stem).sort_values(keys).reset_index(drop=True)
    actual=pd.read_csv(file).sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, atol=tolerance,
                                  rtol=tolerance, check_exact=False, obj=file.name)


def run():
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled.')
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()!=EXPECTED:
        raise ValueError('Unexpected Supplementary_Data.zip')
    grid=pd.read_csv(ROOT/'article/alfa/decision_grid.csv')
    assert len(grid)==4625 and grid.y.sum()==766 and grid.sequence.nunique()==46
    assert grid.day.nunique()==5 and grid[grid.y==1].sequence.nunique()==36
    assert np.array_equal(grid.row,np.arange(4625))
    for name in ['ranking_scores','cal_oof']:
        score=read(name)
        assert set(score.seed)=={17,41,83}
        for _,block in score.groupby('seed'):
            aligned=block.sort_values('row').reset_index(drop=True).rename(columns={'t':'second'})
            pd.testing.assert_frame_equal(aligned[grid.columns],grid,check_dtype=False)
    out=ROOT/'replay'
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        art=Path(tmp)/'article'
        journal=art/'journal'
        analysis=journal/'analysis'
        results=art/'results'
        for sub in [results, analysis, journal/'build']:
            sub.mkdir(parents=True)
        for name in ['alfa/manifest.csv','alfa/fault_intervals.csv','input/izler.json','input/gyro_example.csv']:
            (art/name).parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT/'article'/name,art/name)
        with ZipFile(ARCHIVE) as z:
            for name in ['cpu_history.csv','iteration_check.csv','matched_rank.csv.gz','matched_cal.csv.gz','original_history.csv']:
                (analysis/name).write_bytes(z.read(name))
            for src,dst in [('cal_oof','cal_oof'),('ranking_scores','predictions'),('attitude','responses')]:
                (results/(dst+'.csv')).write_bytes(z.read(src+'.csv'))
        def execute(cwd,script,*args):
            subprocess.run([sys.executable,'-B',str(ROOT/'article'/script),*args],cwd=cwd,check=True)
        execute(art,'src/alarms.py','--from-scores')
        execute(journal,'journal/code/aggregate.py','--from-scores')
        execute(journal,'journal/code/exhibits.py')
        for name,keys in {
            'cal_metrics':['model'], 'cal_events':['model','seed','seq'],
            'orin_daily':['model','day','seed'], 'orin_aggregate':['model'],
            'matched_daily':['model','day','seed'], 'matched_aggregate':['model'],
            'cpu_summary':['model','step'], 'paired':['first','second'],
            'alarm_sweep':['model','quantile'], 'thresholds':['model','day','seed','quantile'],
            'cpu_events':['model','seq','seed'],
        }.items():
            path=(results if name.startswith('cal_') else analysis)/(name+'.csv')
            compare(path,keys)
            shutil.copyfile(path,out/path.name)
        # The angle CSV is rounded. Reconstructing the 32-bit residuals can change
        # the order of near ties. Report this separate check at a lower precision.
        compare(analysis/'residual_only.csv',['day','method'],tolerance=1e-5)
        shutil.copyfile(analysis/'residual_only.csv',out/'residual_only.csv')
        assert len(list((journal/'manuscript/figures').glob('*.pdf')))==10
        shutil.copytree(journal/'manuscript',out,dirs_exist_ok=True)
        shutil.copyfile(analysis/'event_index.csv',out/'event_index.csv')
    print('Verified 405 model/day/seed rows, alarm transitions, CPU controls and 10 figures.')
    print('Outputs:',out)


if __name__=='__main__':
    run()
