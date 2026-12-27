"""One-ULP sensitivity with a matched zero-rate random-draw control."""
from pathlib import Path
import struct
import subprocess
import tempfile
from export_research_bundle import ROOT, verify


def run(separate):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/'probe'
        flags = ['-DORACLARVA_PROBE_SEPARATE_STIMULUS'] if separate else []
        subprocess.run(['c++',*flags,'-O3','-std=c++17','-ffp-contract=off',
                        *(ROOT/f'native/{name}.cpp' for name in
                          ('mobile_brain','mobile_plasticity','odor_rng_probe')), '-o',exe],check=True)
        for seed in range(6):
            folder = ROOT/'data/local/research98'/f'seed{seed}'
            if verify(folder)['seed'] != seed:
                raise ValueError('invalid seed')
            header = (folder/'brain.orn').read_bytes()
            magic,stored,gain,beta,tau,_,n = struct.unpack_from('<8sIddddI',header)
            if stored!=seed or magic!=b'OLORN001' or (gain,tau,beta)!=(48000,1,1) or not 0<n<=3066:
                raise ValueError('unexpected transducer')
            result = subprocess.check_output([exe,folder,str(n)],text=True).strip()
            if separate and result != '-1 0 0':
                raise ValueError('residual divergence')
            print('split' if separate else 'shared',seed,n,result)


if __name__ == '__main__':
    run(False)
    run(True)
