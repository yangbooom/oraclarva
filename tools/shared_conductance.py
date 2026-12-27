"""Touch probe with semi-implicit A27h inhibition. Build only in a temporary tree."""
from pair_touch_factorial import (DEST as BASE,clock,transform,host,cases_for_touch,DT,Path,
    ThreadPoolExecutor,shutil,subprocess,np,tempfile,score,json)

DEST=BASE.parent/'shared_conductance98'


def substitute(path,token,replacement):
    text=path.read_text()
    if text.count(token)!=1:
        raise ValueError(f'changed source: {path}')
    path.write_text(text.replace(token,replacement))


def build(root,driver='research_reignition', *, preserve_feedback=False, pair_boundary=False, indexed=False):
    native=root/'native'
    native.mkdir()
    for ext in ('cpp','hpp','h','inc'):
        for p in (host.ROOT/'native').glob('*.'+ext):
            shutil.copyfile(p,native/p.name)
    if not preserve_feedback:
        substitute(native/'mobile_feedback.hpp','const double forward = std::max(0., 1. - pair_gate);',
               'const double forward = 1.;')
    core=native/'lif_core.cpp'
    substitute(core,'#include "lif_core.hpp"','#include "lif_core.hpp"\ndouble observed_min = 0.;')
    substitute(core,'voltage_v_[neuron_id] += dv;', '''
    voltage_v_[neuron_id] += dv;
    if (neuron_count_==344 && neuron_id>=13 && neuron_id<=18) {
      const double rest=config_.v_rest_v;
      const double inh=inhibitory_current_a_[neuron_id] + (external_a<0 ? -external_a : 0.);
      const double ratio=config_.dt_s/config_.tau_m_s*config_.resistance_ohm*inh/(rest+.075);
      if (inh>0) voltage_v_[neuron_id]=rest+(voltage_v_[neuron_id]-rest)/(1.+ratio);
      if (voltage_v_[neuron_id]<observed_min) observed_min=voltage_v_[neuron_id];
    }''')
    substitute(native/'research_reignition.cpp','return std::cout.good()?0:1;', '''
  extern double observed_min;
  std::cout.write(reinterpret_cast<const char*>(&observed_min),sizeof(double));
  return std::cout.good()?0:1;''')
    if driver=='boundary_loop':
        substitute(native/'boundary_loop.cpp','return std::cout.good()?0:3;', """
  extern double observed_min;
  std::cout.write(reinterpret_cast<const char*>(&observed_min),sizeof(double));
  return std::cout.good()?0:3;""")
    if driver=='research_host' and pair_boundary:
        substitute(native/'research_host.cpp','#include "research_loop.hpp"',
                   '#define ORACLARVA_TEST_PAIR_BOUNDARY\n#include "research_loop.hpp"')
    if driver=='research_host':
        substitute(native/'research_host.cpp','return std::cout.good() ? 0 : 1;', '''
    extern double observed_min;
    std::cout.write(reinterpret_cast<const char*>(&observed_min),sizeof(double));
    return std::cout.good() ? 0 : 1;''')
    prev=host.ROOT
    try:
        host.ROOT=root
        return host.build(root,driver=driver,counter=indexed,thin=indexed)
    finally:
        host.ROOT=prev


def run(exe,root,case):
    source,s,stimulus,_,_=case
    folder=root/str(s)
    shutil.copytree(source,folder)
    path=folder/'axial'
    bridge=folder/'axial.bridge'
    bridge.write_text(clock(bridge.read_text(),path.read_text()))
    path.write_text(transform(path.read_text(),True))
    raw=subprocess.check_output([exe,folder],input=stimulus)
    a=np.frombuffer(raw[:-8],DT).reshape(40000)
    x,y=a['trace'],a['events']
    low=float(np.frombuffer(raw[-8:],'<f8')[0])
    assert np.isfinite(low) and low<=-.065
    with np.load(BASE/f'{s}-10.npz') as z:
        orig=score(z['trace'],z['events'])
    result=score(x,y)
    np.savez_compressed(DEST/f'{s}.npz',trace=x,events=y,minimum=low)
    print(s,low,round(result['backup'],2),round(result['resume'],2),flush=True)
    return dict(seed=s,low=low,original=orig,probe=result)


if __name__=='__main__':
    cases=cases_for_touch()
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=build(root)
        with ThreadPoolExecutor(6) as pool:
            rows=list(pool.map(lambda c:run(exe,root,c),cases))
    assert sorted(r['seed'] for r in rows)==list(range(6))
    summary={m:{k:sum(int(r[m][k]) for r in rows) for k in ('retreat','success')} for m in ('original','probe')}
    passed=min(r['low'] for r in rows)>=-.075 and all(summary['probe'][k]>=v for k,v in summary['original'].items())
    print(summary,passed)
    (DEST/'report.json').write_text(json.dumps(dict(rows=rows,summary=summary,passed=passed),indent=2))
