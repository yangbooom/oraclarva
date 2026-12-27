"""Compare original and thinned ORN background schedules under inhibition."""
import hashlib
import subprocess
from pathlib import Path
import tempfile
from export_research_bundle import ROOT, verify


def probe(thin):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/'probe'
        flags = ['-DORACLARVA_PROBE_COUNTER']
        if thin:
            flags.append('-DORACLARVA_PROBE_THIN')
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off',*flags,
                        *(ROOT/f'native/{s}.cpp' for s in
                          ('mobile_brain','mobile_plasticity','odor_background_probe')),
                        '-o',exe],check=True)
        strong = 0
        hashes = []
        ref = Path(tmp)/"uniform.bin"
        for seed in range(6):
            folder = ROOT/'data/local/research98'/f'seed{seed}'
            if verify(folder)['seed']!=seed:
                raise ValueError('wrong seed')
            md,sd,mc,sc = map(int,subprocess.check_output([exe,folder,ref]).split())
            with ref.open("rb") as stream:
                hashes.append(hashlib.file_digest(stream,"sha256").hexdigest())
            print(thin,seed,md,sd,mc,sc,hashes[-1][:12])
            if thin and (md or sd):
                raise ValueError('schedule drift')
            strong += sc>0
        if strong<5:
            raise ValueError('strong control failed')
        return hashes


if __name__=='__main__':
    if probe(False) != probe(True):
        raise ValueError('uniform trace drift')
