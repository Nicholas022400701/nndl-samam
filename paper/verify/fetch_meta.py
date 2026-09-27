"""Fetch primary bibliographic records for refs.bib. Output: verify/arxiv_meta.json, verify/crossref_meta.json.
Usage: python3 fetch_meta.py  (run from paper/verify; needs internet)."""
import json,re,sys,time,urllib.request,html
ua={'User-Agent':'Mozilla/5.0 (nndl-samam refs check; mailto:ouzihao@nicholasu.wecom.work)'}
arx={'s4':'2111.00396','mamba':'2312.00752','mamba2':'2405.21060','vmamba':'2401.10166','vim':'2401.09417','mambair':'2402.15648',
 'gatys2015':'1508.06576','adain':'1703.06868','wct':'1705.08086','sanet':'1812.02342','adaattn':'2108.03647','stytr2':'2105.14576',
 'artflow':'2103.16877','cast':'2205.09542','lpips':'1801.03924','artfid':'2207.12280','fid':'1706.08500',
 'ruder2016':'1604.08610','mccnet':'2009.08003','reconet':'1807.01197','chen2017coherent':'1703.09211','raft':'2003.12039',
 'erf':'1701.04128','davis2017':'1704.00675','coco':'1405.0312','samam':'2503.15934','styleid':'2312.09008','mambast':'2409.10385','vgg':'1409.1556',
 'adaconv':'2108.03647'}
dois={'gatys2016':'10.1109/CVPR.2016.265','adain':'10.1109/ICCV.2017.167','adaconv':'10.1109/CVPR46437.2021.00788','artflow':'10.1109/CVPR46437.2021.00092',
 'stytr2':'10.1109/CVPR52688.2022.01104','adaattn':'10.1109/ICCV48922.2021.00658','sanet':'10.1109/CVPR.2019.00603','lpips':'10.1109/CVPR.2018.00068',
 'artfid':'10.1007/978-3-031-16788-1_34','ruder2016':'10.1007/978-3-319-45886-1_3','raft':'10.1007/978-3-030-58536-5_24','coco':'10.1007/978-3-319-10602-1_48',
 'cast':'10.1145/3528233.3530736','rerevst':'10.1109/TIP.2020.3024018','mambair':'10.1007/978-3-031-72649-1_13','styleid':'10.1109/CVPR52733.2024.00840',
 'samam':'10.1109/CVPR52734.2025.02651','erf':'','mccnet':'10.1609/aaai.v35i2.16208','vim':'','chen2017coherent':'10.1109/ICCV.2017.126','reconet':'10.1109/WACV45572.2020.9093466'}
def get(url):
  r=urllib.request.Request(url,headers=ua)
  with urllib.request.urlopen(r,timeout=40) as f: return f.read().decode('utf-8','replace')
out={}
for k,i in arx.items():
  if i in [v.get('id') for v in out.values()]: 
    out[k]=dict(next(v for v in out.values() if v.get('id')==i)); continue
  try:
    h=get(f'https://arxiv.org/abs/{i}')
    m=lambda n: [html.unescape(x) for x in re.findall(rf'<meta name="{n}" content="([^"]*)"',h)]
    api=get(f'https://export.arxiv.org/api/query?id_list={i}')
    jr=re.findall(r'<arxiv:journal_ref[^>]*>([^<]*)</arxiv:journal_ref>',api); doi=re.findall(r'<arxiv:doi[^>]*>([^<]*)</arxiv:doi>',api)
    out[k]={'id':i,'title':(m('citation_title') or [''])[0],'authors':m('citation_author'),'date':(m('citation_date') or [''])[0],'journal_ref':jr,'doi':doi}
    print(k,i,'|',out[k]['title'][:70],'|',len(out[k]['authors']),'authors |',out[k]['date'],'|',jr,doi,flush=True)
  except Exception as e:
    out[k]={'id':i,'error':str(e)}; print(k,i,'ERROR',e,flush=True)
  time.sleep(3.2)
json.dump(out,open('arxiv_meta.json','w'),indent=1,ensure_ascii=False)
cr={}
for k,d in dois.items():
  if not d: continue
  try:
    j=json.loads(get(f'https://api.crossref.org/works/{d}'))['message']
    cr[k]={'doi':d,'title':j.get('title'),'container':j.get('container-title'),'page':j.get('page'),'volume':j.get('volume'),'issue':j.get('issue'),
      'issued':j.get('issued',{}).get('date-parts'),'authors':[f"{a.get('given','')} {a.get('family','')}".strip() for a in j.get('author',[])],'publisher':j.get('publisher'),'event':j.get('event',{}).get('name') if isinstance(j.get('event'),dict) else None}
    print('CR',k,d,'|',(cr[k]['title'] or [''])[0][:60],'|',(cr[k]['container'] or [''])[0][:50],'|',cr[k]['page'],cr[k]['issued'],flush=True)
  except Exception as e:
    cr[k]={'doi':d,'error':str(e)}; print('CR',k,d,'ERROR',e,flush=True)
  time.sleep(1.0)
json.dump(cr,open('crossref_meta.json','w'),indent=1,ensure_ascii=False)
