"""Offline chart. Read only aggregate tables; no paths or network embedded."""
from summarize import HERE,read,json
def main():
    payload={k:read(k+'.csv') for k in ['runs','summary','contrasts']}
    assert len(payload['runs'])==80 and len(payload['summary'])==16
    html=(HERE/'viewer.template').read_text()
    assert html.count('__RESULTS__')==1
    (HERE/'compare.html').write_text(html.replace('__RESULTS__',json.dumps(payload)))
if __name__=='__main__':main()
