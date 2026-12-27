"""Same-order reward specificity in archived frozen neural readouts."""
from matched_omission import load,OUT,OMIT,NAMES
from score_matched_a import np,contrasts,json,DEST,ORDERS,ARMS,stats


def neural():
    data=[(load(OUT,s),load(OMIT,s)) for s in range(6)]
    results={}
    for mode in ('square','triangle'):
        for name,sign in (('valence',1),('PDM-DN',-1)):
            i=NAMES.index(name)
            panel={}
            for odor in 'AB':
                values={g:np.empty((6,2)) for g in ARMS}
                for s,(paired,blank) in enumerate(data):
                    for j,o in enumerate(ORDERS):
                        for g in ('A+','B+'):
                            key=(o.index(g[0])+1,g,mode,odor)
                            values[g][s,j]=sign*paired[key][i]
                            if g=='B+':
                                assert values['omit'][s,j]==sign*blank[key][i]
                            values['omit'][s,j]=sign*blank[key][i]
                panel[odor]=values
            result=contrasts(panel['A'],panel['B'])
            results[mode+'_'+name]=result
            print(mode,name,[(round(result[k]['mean'],3),result[k]['positive']) for k in 'AB'],result['joint'])
    return results


def compare(results,movement):
    out={}
    for key,result in results.items():
        out[key]={}
        for odor in 'AB':
            a=np.array(result[odor]['seed'])
            b=np.array(movement[odor]['seed'])
            out[key][odor]=dict(both_positive=int(((a>0)&(b>0)).sum()),
                                both_negative=int(((a<0)&(b<0)).sum()),zero=int(((a==0)|(b==0)).sum()))
    return out


if __name__=='__main__':
    results=neural()
    if (DEST/'report.json').exists():
        results['signs']=compare(results,json.loads((DEST/'report.json').read_text())['center'])
    (DEST/'neural.json').write_text(json.dumps(results,indent=2))
